"""Standalone worker: execute with BulkRNABert's Python, not Omiclass's Python."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import hashlib


def encoder_random_key(jax, seed=None):
    """Omitted seeds retain the original key for historical saved-model replay."""
    return jax.random.PRNGKey(0 if seed is None else int(seed))


def require_requested_backend(jax, requested):
    """Fail before reading weights if a GPU request cannot be fulfilled."""
    if requested == 'gpu':
        from jaxlib import xla_extension
        if not hasattr(xla_extension, 'GpuAllocatorConfig'):
            raise RuntimeError('BulkRNABERT requires a CUDA-enabled jaxlib build; '
                'installed jaxlib is CPU-only. Use the isolated BulkRNABERT CUDA runtime; '
                'CPU fallback is disabled.')
        devices = jax.devices('cuda')
        if not devices or any(device.platform != 'gpu' for device in devices):
            raise RuntimeError('BulkRNABERT GPU was requested but CUDA devices are unavailable; CPU fallback is disabled')


def tokenize_values(values, *, input_scale, config, tokenizer, preprocess):
    """Keep official log preprocessing and tokenizer max normalization separate."""
    import numpy as np
    import pandas as pd
    batch = np.array(values, copy=True)
    if (batch.ndim != 2 or batch.shape[1] != config.n_genes or not len(batch)
            or not np.isfinite(batch).all() or (batch < 0).any() or (batch.sum(1) <= 0).any()):
        raise ValueError('Invalid worker TPM/log10(TPM+1) values or vocabulary width')
    if input_scale == 'tpm':
        prepared = preprocess(pd.DataFrame(batch), config)
    elif input_scale == 'log10_tpm':
        prepared = batch
    else:
        raise ValueError('Unsupported worker input scale')
    tokens = np.asarray(tokenizer.batch_tokenize(prepared))
    if (tokens.shape != batch.shape or not np.isfinite(tokens).all()
            or not np.equal(tokens, np.floor(tokens)).all()
            or tokens.min() < 0 or tokens.max() >= config.n_expressions_bins):
        raise ValueError('TPM exceeds checkpoint tokenizer bins or token layout; do not clip silently. Check input scale/checkpoint.')
    return tokens.astype(np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-directory', type=Path, required=True)
    parser.add_argument('--model-name', default='bulk_rna_bert_gtex_encode')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--device', choices=['auto', 'cpu', 'gpu'], default='auto')
    parser.add_argument('--input-scale', choices=['tpm', 'log10_tpm'], default='tpm')
    parser.add_argument('--seed', type=int, default=None,
                        help='Runtime seed; omitted by historical callers to retain key 0')
    parser.add_argument('--token-dir', type=Path)
    parser.add_argument('--shape-only', action='store_true', help='Load weights and trace output shape without allocating attention tensors.')
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError('batch-size must be positive')
    sys.path.insert(0, str(args.root_dir.resolve()))
    # Load sibling framework code, never another environment's site-packages.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bulkrnabert_runtime import execution, prepare_cuda_libraries
    prepare_cuda_libraries(args.device)
    with execution(args.root_dir, args.device):
        _extract(args)


def _extract(args):

    import numpy as np
    import pandas as pd
    import haiku as hk
    import jax
    import jax.numpy as jnp
    require_requested_backend(jax, args.device)
    from bulkrnabert_runtime import runtime_report
    actual_runtime = runtime_report(jax)
    print('[bulkrnabert] runtime: ' + json.dumps(actual_runtime, sort_keys=True), flush=True)
    from multiomics_open_research.bulk_rna_bert.pretrained import get_bulkrnabert_pretrained_model
    from multiomics_open_research.common.preprocess import preprocess_omic

    parameters, forward_fn, tokenizer, config = get_bulkrnabert_pretrained_model(
        args.model_name, embeddings_layers_to_save=(4,),
        checkpoint_directory=str(args.checkpoint_directory.resolve()),
    )
    if (config.n_genes, config.embed_dim, config.num_layers) != (19062, 256, 4):
        raise ValueError('Checkpoint must have n_genes=19062, embed_dim=256, num_layers=4.')
    if not config.use_log_normalization or not config.use_max_normalization:
        raise ValueError('Checkpoint must enable official log and max normalization.')
    if not np.isfinite(config.normalization_factor) or config.normalization_factor <= 0 or config.n_expressions_bins < 2:
        raise ValueError('Checkpoint tokenizer normalization factor/bins are invalid')
    with np.load(args.input, allow_pickle=False) as bundle:
        tpm = bundle['tpm'].copy()
        ids = bundle['sample_ids'].copy()
        gene_ids = bundle['gene_ids'].astype(str) if 'gene_ids' in bundle else None
    if tpm.shape != (len(ids), 19062) or not len(ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError('Invalid worker input shape or sample IDs.')
    if not np.isfinite(tpm).all() or (tpm < 0).any() or (tpm.sum(axis=1) <= 0).any():
        raise ValueError('Invalid worker TPM values.')
    if gene_ids is not None and (gene_ids.shape != (config.n_genes,) or len(set(gene_ids)) != len(gene_ids)
                                 or any(not gene.strip() for gene in gene_ids)):
        raise ValueError('Invalid worker gene identity order')
    forward = hk.transform(forward_fn)
    key = encoder_random_key(jax, args.seed)

    def pooled(tokens):
        result = forward.apply(parameters, key, tokens)['embeddings_4']
        if result.shape != (tokens.shape[0], 19062, 256):
            raise ValueError(f'Unexpected embeddings_4 shape: {result.shape}')
        return (result, result.mean(axis=1)) if args.token_dir is not None else result.mean(axis=1)

    infer = jax.jit(pooled)
    embeddings = []
    records = []
    if args.token_dir is not None:
        if gene_ids is None:
            raise ValueError('Full-token extraction requires the aligned vocabulary gene identities')
        args.token_dir.mkdir(parents=True, exist_ok=False)
        np.save(args.token_dir / 'gene_ids.npy', gene_ids, allow_pickle=False)
    for start in range(0, len(ids), args.batch_size):
        batch = tpm[start:start + args.batch_size].copy()
        tokens = tokenize_values(batch, input_scale=args.input_scale, config=config,
                                 tokenizer=tokenizer, preprocess=preprocess_omic)
        tokens = jnp.asarray(tokens, dtype=jnp.int32)
        if args.shape_only:
            shape = jax.eval_shape(lambda x: forward.apply(parameters, key, x)['embeddings_4'], tokens).shape
            print(json.dumps({'embeddings_4_shape': list(shape), 'jax': jax.__version__}), flush=True)
            return
        inferred = infer(tokens)
        if args.token_dir is not None:
            contextual, pooled_values = inferred
            for offset, values in enumerate(np.asarray(contextual, dtype=np.float32)):
                filename = f"record_{len(records):08d}.npy"
                np.save(args.token_dir / filename, values, allow_pickle=False)
                records.append(dict(sample_id=str(ids[start+offset]), view=0, file=filename,
                                    gene_ids_file='gene_ids.npy'))
            inferred = pooled_values
        embeddings.append(np.asarray(inferred, dtype=np.float32))
        print(f'[bulkrnabert] Extracted {min(start + args.batch_size, len(ids))}/{len(ids)} samples', flush=True)
    embeddings = np.concatenate(embeddings)
    if embeddings.shape != (len(ids), 256) or not np.isfinite(embeddings).all():
        raise ValueError('Invalid pooled embeddings.')
    metadata = {'embeddings_4_shape': [min(args.batch_size, len(ids)), 19062, 256],
                'pool_axis': 1, 'normalization_factor': float(config.normalization_factor),
                'encoder_seed': 0 if args.seed is None else args.seed,
                'seed_source': 'fixed JAX PRNGKey(0)' if args.seed is None else 'worker --seed',
                'input_scale': args.input_scale, 'max_normalization': 'official tokenizer, once',
                'jax': jax.__version__, 'haiku': hk.__version__, 'numpy': np.__version__,
                'python_executable': sys.executable,
                'execution_runtime': actual_runtime,
                'devices': [str(d) for d in jax.devices()]}
    maps = Path('/proc/self/maps')
    if maps.is_file():
        metadata['loaded_cuda_libraries'] = sorted({line.split(maxsplit=5)[-1] for line in maps.read_text().splitlines()
            if '/' in line and any(name in line for name in
                ('libcuda','libcublas','libcudnn','libcufft','libcusolver','libcusparse','libnccl','libnvrtc','libnvJitLink'))})
    import resource
    metadata['process_high_water_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metadata['device_memory_stats']=[]
    for device in jax.devices():
        try:
            stats=device.memory_stats() if hasattr(device,'memory_stats') else None
            metadata['device_memory_stats'].append({k:int(v) for k,v in stats.items()} if stats else None)
        except Exception:
            metadata['device_memory_stats'].append(None)
    if args.token_dir is not None:
        schema = dict(version=1, backend='bulkrnabert', token_count=config.n_genes,
            embedding_width=config.embed_dim, identity_mode='fixed_gene_order',
            gene_order_sha256=hashlib.sha256(json.dumps(gene_ids.tolist(), ensure_ascii=True,
                separators=(',', ':')).encode()).hexdigest())
        manifest = dict(format_version=1, backend="bulkrnabert",
                        metadata=dict(num_views=1, token_schema=schema), records=records)
        (args.token_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(args.output, embeddings=embeddings, sample_ids=ids,
                        metadata=json.dumps(metadata, sort_keys=True))


if __name__ == '__main__':
    main()
