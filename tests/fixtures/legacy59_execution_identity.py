"""Frozen identity functions from 59e5612; fixture only, never training code."""

def source_identity():
    global _identity, _identity_context
    compatibility = os.environ.get('OMICLASS_EXECUTION_COMPATIBILITY')
    if _identity is None or compatibility != _identity_context:
        root = Path(__file__).resolve().parents[1]
        digest = hashlib.sha256()
        paths = sorted([*root.rglob('*.py'), *root.rglob('*.R')])
        if compatibility:
            manifest = json.loads(Path(compatibility).read_text())
            observed = {str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
            repaired = {k: v for k, v in manifest['repaired_implementation'].items() if k.startswith('omiclass/')}
            if observed != repaired:
                raise ValueError('Execution compatibility source verification failed; old caches were preserved')
            for relative in sorted(k for k in manifest['original_implementation'] if k.startswith('omiclass/')):
                original = manifest['original_source_overrides'].get(relative)
                content = original.encode() if original is not None else (root.parent / relative).read_bytes()
                if hashlib.sha256(content).hexdigest() != manifest['original_implementation'][relative]:
                    raise ValueError('Execution compatibility baseline verification failed: ' + relative)
                digest.update(str(Path(relative).relative_to('omiclass')).encode())
                digest.update(content)
        else:
            for path in paths:
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
        import importlib.metadata
        for name in ('numpy', 'pandas', 'scikit-learn', 'scikit-optimize',
                     'imbalanced-learn', 'scipy', 'xgboost', 'lightgbm', 'rpy2', 'torch', 'jax', 'jaxlib'):
            try:
                digest.update((name + importlib.metadata.version(name)).encode())
            except importlib.metadata.PackageNotFoundError:
                pass
        libraries = [Path(p) for variable in ('R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE')
                     for p in os.environ.get(variable, '').split(os.pathsep) if p]
        if os.environ.get('R_HOME'):
            libraries.append(Path(os.environ['R_HOME']) / 'library')
        for library in sorted(set(libraries)):
            for package in ('limma', 'edgeR', 'sva', 'preprocessCore'):
                description = library / package / 'DESCRIPTION'
                if description.is_file():
                    digest.update(description.read_bytes())
        _identity = digest.hexdigest()
        _identity_context = compatibility
    return _identity

def scientific(value, fit_ids=None):
    """Canonical estimator parameters, excluding only execution resources/paths."""
    if hasattr(value, 'model_dump'):
        return scientific(value.model_dump(mode='json'), fit_ids)
    if hasattr(value, 'get_params') and not isinstance(value, type):
        params = value.get_params(deep=False).copy()
        # These constructor inputs may contain rows outside the current fit.
        if type(value).__name__ == 'TrainingPreprocessor':
            raw, meta = params.get('raw_expression'), params.get('metadata')
            params['raw_expression'] = raw.loc[:, fit_ids] if params.get('de') and raw is not None and fit_ids is not None else None
            params['metadata'] = meta.loc[fit_ids] if (params.get('de') or params.get('reference')) and meta is not None and fit_ids is not None else None
            config = params['cfg'].model_dump(mode='json')
            params['cfg'] = {k: config[k] for k in ('project', 'de', 'de_gene_selection',
                'surface_markers', 'batch_correction', 'normalization', 'cptac_ms_preprocessing') if k in config}
            params['cfg']['runtime'] = {k: config['runtime'][k] for k in ('log_transform', 'min_features', 'random_state')}
        return (type(value).__module__, type(value).__qualname__, scientific(params, fit_ids))
    if isinstance(value, dict):
        if isinstance(value.get('project'), dict) and 'runtime' in value:
            value = dict(value)
            value['project'] = {k: v for k, v in value['project'].items()
                                if k not in {'name', 'out_dir', 'split_data_dir'}}
            if isinstance(value.get('batch_correction'), dict):
                value['batch_correction'] = {k: v for k, v in value['batch_correction'].items()
                                             if k != 'training_samples_path'}
        resources = {'annotation_path', 'gene_lengths_path', 'control_genes_path', 'rscript_path',
                     'gene_mapping_path', 'vocabulary_path', 'checkpoint_path', 'graph_path',
                     'graph_weights_path', 'gene_embedding_path', 'interested_gene_path'}
        def item(k, v):
            if k in resources and v and Path(v).is_file():
                path = Path(v).resolve()
                stat = path.stat()
                signature = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
                if signature not in _resource_hashes:
                    _resource_hashes[signature] = digest(path)
                return dict(path=str(path), sha256=_resource_hashes[signature])
            return scientific(v, fit_ids)
        return {k: item(k, v) for k, v in value.items()
                if k not in {'n_jobs', 'nthread', 'num_threads', 'work_dir', 'out_dir',
                             'split_data_dir', 'verbose', 'verbosity', 'progress_context'}}
    if isinstance(value, (tuple, list)):
        return [scientific(v, fit_ids) for v in value]
    return value
