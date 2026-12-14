"""Native JAX/Haiku regression, explicit CPU only; no experiment launches."""
import json
import os
from pathlib import Path
import sys

os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:8]))
ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path('/data01/private/projects/omiclass/BulkRNABert')
sys.path[:0] = [str(ROOT), str(VENDOR)]
import numpy as np
import haiku as hk
import jax
import jax.numpy as jnp
from multiomics_open_research.common import layers
from multiomics_open_research.bulk_rna_bert import model
from multiomics_open_research.bulk_rna_bert.config import BulkRNABertConfig
from full_runs.tools.bulkrnabert_attention import bounded_attention
from full_runs.tools.bulkrnabert_validation import load_checkpoint, executable, prefix_reference

key = jax.random.PRNGKey(11)
original_attention, original_model = layers.MultiHeadAttention, model.BulkRNABert
errors = []
oracle_errors = []
cases = 0
for batch, length, keys, chunk in ((1, 17, 19, 1), (2, 37, 41, 8), (2, 13, 13, 64)):
    rng = np.random.RandomState(11)
    q = jnp.asarray(rng.normal(size=(batch,length,16)), dtype=jnp.float32)
    kv = jnp.asarray(rng.normal(size=(batch,keys,16)), dtype=jnp.float32)
    for mode in ('none', 'broadcast_mask', 'full_mask_bias'):
        mask = None if mode == 'none' else jnp.ones((batch,1,1,keys), dtype=bool).at[..., -1].set(False)
        bias = None
        if mode == 'full_mask_bias':
            mask = jnp.broadcast_to(mask, (batch,1,length,keys))
            bias = jnp.asarray(rng.normal(size=(batch,2,length,keys)), dtype=jnp.float32)
        def forward(q, kv):
            return layers.MultiHeadAttention(2,8,name='attention')(q,kv,kv,mask,bias)['embeddings']
        dense = hk.transform(forward)
        params = dense.init(key,q,kv)
        expected = jax.jit(dense.apply)(params,key,q,kv)
        with bounded_attention(VENDOR,chunk):
            blocked = hk.transform(forward)
            init = blocked.init(key,q,kv)
            assert params.keys() == init.keys()
            for module in params:
                for name in params[module]:
                    np.testing.assert_array_equal(params[module][name],init[module][name])
            actual = jax.jit(blocked.apply)(params,key,q,kv)
        np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-5)
        # An independent float64 NumPy reference checks the actual production
        # blocked module against the formula, not just another JAX execution.
        def linear(array,name):
            weights=params['attention/'+name]
            return np.asarray(array,dtype=np.float64) @ np.asarray(weights['w'],dtype=np.float64) + np.asarray(weights['b'],dtype=np.float64)
        oq=linear(q,'query').reshape(batch,length,2,8)
        ok=linear(kv,'key').reshape(batch,keys,2,8)
        ov=linear(kv,'value').reshape(batch,keys,2,8)
        scores=np.einsum('bqhd,bkhd->bhqk',oq,ok)/np.sqrt(8.)
        if mask is not None: scores=np.where(np.asarray(mask),scores,-1e30)
        if bias is not None: scores=scores+np.asarray(bias,dtype=np.float64)
        weights=np.exp(scores-scores.max(axis=-1,keepdims=True))
        weights=weights/weights.sum(axis=-1,keepdims=True)
        oracle=linear(np.einsum('bhqk,bkhd->bqhd',weights,ov).reshape(batch,length,16),'mha_output')
        np.testing.assert_allclose(actual,oracle,atol=1e-5,rtol=1e-5)
        oracle_errors.append(float(np.max(np.abs(np.asarray(actual)-oracle))))
        errors.append(float(np.max(np.abs(np.asarray(actual)-np.asarray(expected)))))
        cases += 1
assert layers.MultiHeadAttention is original_attention and model.BulkRNABert is original_model

cfg = BulkRNABertConfig(n_genes=37,n_expressions_bins=64,embed_dim=16,init_gene_embed_dim=8,
    project_gene_embedding=True,num_attention_heads=2,key_size=8,ffn_embed_dim=32,num_layers=2,
    use_gradient_checkpointing=True,gene2vec_weights_path='unused',embeddings_layers_to_save=(2,),
    use_log_normalization=True,use_max_normalization=True,normalization_factor=5.)
tokens = jnp.asarray(np.random.RandomState(11).randint(0,64,(2,37)))
forward = hk.transform(model.build_bulk_rna_bert_forward_fn(cfg,model_name='bulk_bert'))
params = forward.init(key,tokens)
expected = jax.jit(forward.apply)(params,key,tokens)
with bounded_attention(VENDOR,8):
    blocked = hk.transform(model.build_bulk_rna_bert_forward_fn(cfg,model_name='bulk_bert'))
    initialized = blocked.init(key,tokens)
    assert params.keys() == initialized.keys()
    for module in params:
        for name in params[module]:
            np.testing.assert_array_equal(params[module][name],initialized[module][name])
    actual = jax.jit(blocked.apply)(params,key,tokens)
    hlo = jax.jit(blocked.apply).lower(params,key,tokens).compiler_ir(dialect='hlo').as_hlo_text()
    assert 'f32[2,2,8,37]' in hlo
    assert 'f32[2,2,37,37]' not in hlo
    assert 'while' in hlo
for name in expected:
    np.testing.assert_allclose(actual[name],expected[name],atol=1e-5,rtol=1e-5)
    errors.append(float(np.max(np.abs(np.asarray(actual[name])-np.asarray(expected[name])))))

# Actual checkpoint contextual embeddings, rather than only random small weights.
params,_,_,cfg = load_checkpoint(VENDOR,VENDOR/'checkpoints')
tokens = np.random.RandomState(11).randint(0,64,(1,cfg.n_genes)).astype(np.int32)
params,cfg,tokens = prefix_reference(params,cfg,tokens)
dense = executable(params,cfg,tokens,contextual=True)
expected = np.asarray(dense(jnp.asarray(tokens)))
with bounded_attention(VENDOR,128):
    blocked = executable(params,cfg,tokens,contextual=True)
    actual = np.asarray(blocked(jnp.asarray(tokens)))
np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=1e-4)
errors.append(float(np.max(np.abs(actual-expected))))

policy_before=jax.config.jax_default_matmul_precision
evidence_dir=Path(os.environ.get('BRNA_PRECISION_TEST_DIR','/tmp/omiclass-brna-precision-investigation/native'))
evidence_dir.mkdir(parents=True,exist_ok=True)
highest_dense=executable(params,cfg,tokens,contextual=True,precision='highest',evidence_path=evidence_dir/'dense')
with bounded_attention(VENDOR,128):
    highest_blocked=executable(params,cfg,tokens,contextual=True,precision='highest',evidence_path=evidence_dir/'blocked')
assert jax.config.jax_default_matmul_precision==policy_before
high_dense=np.asarray(highest_dense(jnp.asarray(tokens)))
high_blocked=np.asarray(highest_blocked(jnp.asarray(tokens)))
np.testing.assert_allclose(high_dense,high_blocked,atol=1e-4,rtol=1e-4)
np.testing.assert_allclose(high_blocked,expected,atol=1e-4,rtol=1e-4)
from full_runs.tools.bulkrnabert_validation import compiler_evidence
for mode in ('dense','blocked'):
    evidence=compiler_evidence(evidence_dir/mode)
    assert evidence['lowered_dot_count']>0
    assert evidence['lowered_dot_count']==evidence['lowered_highest_dot_count']

for chunk in (0,-1):
    try:
        with bounded_attention(VENDOR,chunk): pass
    except ValueError: pass
    else: raise AssertionError('Invalid chunk accepted')
try:
    with bounded_attention(VENDOR):
        raise RuntimeError('simulate failed extraction')
except RuntimeError: pass
assert layers.MultiHeadAttention is original_attention and model.BulkRNABert is original_model
# Requested attention-map exports must fail instead of silently omitting them.
map_cfg = cfg.copy(update={'attention_layers_to_save':(1,)})
with bounded_attention(VENDOR):
    try:
        executable(params,map_cfg,tokens)
    except ValueError as error:
        assert 'attention maps' in str(error)
    else: raise AssertionError('Dense attention exports were silently removed')

# Production bootstrap actually enters and restores the same bounded context.
from full_runs.tools import bulkrnabert_cuda_python as bootstrap
seen=[]
bootstrap.configure_cuda = lambda jax: None  # routing test only; not a CUDA claim
bootstrap.runpy.run_path = lambda path,run_name: seen.append(
    layers.MultiHeadAttention is not original_attention and jax.config.jax_default_matmul_precision=='float32')
bootstrap.main([str(bootstrap.WORKER),'--device','gpu','--root-dir',str(VENDOR)])
assert seen == [True] and layers.MultiHeadAttention is original_attention
assert jax.config.jax_default_matmul_precision==policy_before
print(json.dumps(dict(status='passed',attention_cases=cases,parameter_arrays_identical=True,
    full_model_outputs=['embeddings_2','logits'],official_prefix_contextual_shape=list(actual.shape),
    largest_absolute_difference=max(errors),query_score_shape=[2,2,8,37],dense_scores_absent=True,
    sequential_loop_present=True,restores_vendor_classes=True,production_routing=True,
    numpy_float64_oracle_max_absolute_difference=max(oracle_errors),
    highest_dense_blocked_max_absolute_difference=float(np.max(np.abs(high_dense-high_blocked))),
    highest_on_all_model_dots=True,precision_context_restored=True,
    device='explicit CPU; no GPU fallback or training')))
