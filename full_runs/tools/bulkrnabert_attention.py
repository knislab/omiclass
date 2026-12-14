"""Bounded-memory execution of the original full-context BulkRNABERT attention.

Only query rows are blocked. Every real query retains all keys/values, its full
softmax denominator, the original FP32 arithmetic and the original parameters.
No model/vendor file is edited. The overrides are local to the dedicated encoder
process and restored when the context exits.
"""
from contextlib import contextmanager
from pathlib import Path
import sys


@contextmanager
def bounded_attention(root_dir, query_chunk_size=128):
    if query_chunk_size < 1:
        raise ValueError('query_chunk_size must be positive')
    root_dir = Path(root_dir).resolve()
    sys.path.insert(0, str(root_dir))
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from multiomics_open_research.common import layers
    from multiomics_open_research.bulk_rna_bert import model
    if not all(Path(module.__file__).resolve().is_relative_to(root_dir) for module in (layers, model)):
        raise ValueError('BulkRNABERT imported from an unexpected vendor directory')
    original_attention, original_model = layers.MultiHeadAttention, model.BulkRNABert

    class QueryBlockedAttention(original_attention):
        def __call__(self, query, key, value, attention_mask=None, attention_weight_bias=None):
            if self._bias_k is not None or self._bias_v is not None or self._rotary_embedding_config:
                raise ValueError('Unsupported attention extensions; refusing to change their semantics')
            # Preserve the original Q/K/V parameter names, projections and order.
            q = self._linear_projection_he_init(query, self.key_size, 'query')
            k = self._linear_projection_he_init(key, self.key_size, 'key')
            v = self._linear_projection_he_init(value, self.value_size, 'value')
            length = q.shape[-3]
            chunk = min(int(query_chunk_size), length)
            padding = (-length) % chunk
            q = jnp.pad(q, [(0,0)]*(q.ndim-3) + [(0,padding),(0,0),(0,0)])
            divisor = jnp.sqrt(self.key_size).astype(query.dtype)

            def prepare_rows(array):
                if array is None:
                    return None
                array = jnp.asarray(array)
                if array.ndim < 2 or array.shape[-2] == 1:
                    return array
                if array.shape[-2] != length:
                    raise ValueError('Unexpected query axis in attention mask/bias')
                return jnp.pad(array, [(0,0)]*(array.ndim-2) + [(0,padding),(0,0)])
            mask, bias = prepare_rows(attention_mask), prepare_rows(attention_weight_bias)
            def rows(array, start):
                if array is None or array.ndim < 2 or array.shape[-2] == 1:
                    return array
                return jax.lax.dynamic_slice_in_dim(array, start, chunk, axis=-2)

            def attend(index):
                start = index * chunk
                q_block = jax.lax.dynamic_slice_in_dim(q, start, chunk, axis=-3)
                scores = jnp.einsum('...thd,...Thd->...htT', q_block, k) / divisor
                if mask is not None:
                    if mask.ndim != scores.ndim:
                        raise ValueError('Attention mask rank differs from attention logits')
                    scores = jnp.where(rows(mask, start), scores, -1e30)
                if bias is not None:
                    scores = scores + rows(bias, start)
                weights = jax.nn.softmax(scores)
                return jnp.einsum('...htT,...Thd->...thd', weights, v)

            # A sequential XLA loop keeps one query block's scores live. It
            # stores only the small output embeddings, never the N x N weights.
            blocks = jax.lax.map(attend, jnp.arange((length + padding)//chunk))
            attention = jnp.moveaxis(blocks, 0, query.ndim-2).reshape(
                *query.shape[:-2], length + padding, self.num_heads, self.value_size)
            attention = attention[..., :length, :, :]
            attention_vec = attention.reshape(*attention.shape[:-2], -1)
            init = hk.initializers.VarianceScaling
            embeddings = hk.Linear(self.model_size,
                w_init=init(2.0,'fan_in','uniform'), b_init=init(2.0,'fan_in','uniform'),
                name='mha_output')(attention_vec)
            return dict(embeddings=embeddings, attention_weights=None)

    class CompactMaskBulkRNABert(original_model):
        @hk.transparent
        def __call__(self, tokens, attention_mask=None):
            if self._config.attention_layers_to_save:
                raise ValueError('Bounded embedding extraction does not export dense attention maps')
            if attention_mask is None:
                # The original all-ones N x N mask has identical rows. Keep its
                # broadcast representation instead of materializing that matrix.
                attention_mask = jnp.ones((tokens.shape[0],1,1,tokens.shape[1]))
            return super().__call__(tokens, attention_mask=attention_mask)

    layers.MultiHeadAttention, model.BulkRNABert = QueryBlockedAttention, CompactMaskBulkRNABert
    try:
        yield dict(implementation='full_context_query_blocks_v1', query_chunk_size=query_chunk_size,
            precision='original', full_keys_and_values=True, dense_attention_maps_exported=False)
    finally:
        layers.MultiHeadAttention, model.BulkRNABert = original_attention, original_model
