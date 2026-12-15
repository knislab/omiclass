"""Native, serialized exact fSVA. The fixed training database is retained."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache

import numpy as np
import pandas as pd

from omiclass.batch.reference import ExpressionReference


@lru_cache(maxsize=16)
def _runtime_identity(rscript, library, script_sha, executable_signature):
    """Include the actual loaded native implementation, R and linked libraries."""
    env = os.environ.copy()
    env.pop('R_HOME', None)
    if library:
        env['R_LIBS_USER'] = library
    code = '''library(sva); library(jsonlite)
    cat(toJSON(list(R=R.version.string, external=extSoftVersion(),
      packages=sapply(loadedNamespaces(), function(p) as.character(packageVersion(p))),
      fsva=deparse(sva::fsva), sva=deparse(sva::sva), session=capture.output(sessionInfo())),
      auto_unbox=TRUE))'''
    result = subprocess.run([rscript, '--vanilla', '-e', code], env=env,
                            capture_output=True, text=True, check=True)
    return hashlib.sha256((script_sha + result.stdout).encode()).hexdigest()


class FrozenSVA(ExpressionReference):
    method = "fsva_exact"

    def __init__(self, design_columns, n_factors=1, input_scale="tpm", rscript_path=None,
                 r_library_path=None, random_state=11):
        super().__init__(input_scale)
        if not design_columns or n_factors < 1:
            raise ValueError("Exact fSVA requires a biological design and positive n_factors")
        self.design_columns = list(design_columns)
        self.n_factors = int(n_factors)
        self.random_state = int(random_state)
        candidate = Path(sys.executable).parent / "Rscript"
        executable = rscript_path or (candidate if candidate.is_file() else shutil.which("Rscript"))
        if not executable:
            raise ValueError("Rscript executable is required for native exact fSVA")
        self.rscript_path = str(Path(executable).resolve())
        if r_library_path is None:
            from omiclass.utils.native import settings
            if settings():
                r_library_path = Path(sys.prefix) / 'lib/R/library'
        self.r_library_path = str(Path(r_library_path).resolve()) if r_library_path else None

    def implementation_identity(self):
        from omiclass.utils.artifacts import checksum
        script = checksum(Path(__file__).with_name('fsva_exact.R')) + checksum(__file__)
        script += checksum(Path(__file__).with_name('reference.py')) + np.__version__ + pd.__version__
        executable = Path(self.rscript_path).stat()
        return _runtime_identity(self.rscript_path, self.r_library_path, script,
                                 (executable.st_size, executable.st_mtime_ns))

    def __getstate__(self):
        from omiclass.utils.artifacts import artifact_root, put, record_handle
        state = {k: v for k, v in vars(self).items() if k != '_artifact_handle'}
        if hasattr(self, 'r_state_') and artifact_root() is not None:
            handle = getattr(self, '_artifact_handle', None)
            if handle is None:
                handle = put(state, 'fsva-references')
                self._artifact_handle = handle
            record_handle(handle)
            return {'_artifact_handle': handle}
        return state

    def __setstate__(self, state):
        from omiclass.utils.artifacts import get
        if set(state) == {'_artifact_handle'}:
            self.__dict__.update(get(state['_artifact_handle'], mmap=True))
        self.__dict__.update(state)

    def save(self, path):
        from omiclass.utils.artifacts import artifact_root
        if artifact_root() is None:
            return super().save(path)
        state = self.__getstate__()
        with Path(path).open('wb') as stream:
            np.savez_compressed(stream, state=np.array(json.dumps(dict(
                version=self.version, method=self.method, reference_handle=state['_artifact_handle']))))

    def _run(self, operation, values, samples, metadata=None):
        with tempfile.TemporaryDirectory(prefix="omiclass_fsva_") as tmp:
            root = Path(tmp)
            genes = [self.genes_[p] for p in self.variable_positions_]
            pd.DataFrame(values, index=genes, columns=samples).to_csv(root / "expression.csv")
            if metadata is not None:
                metadata.to_csv(root / "metadata.csv")
            else:
                # memoryview streams the already contiguous byte array/mmap;
                # tobytes() allocated another complete R reference in RAM.
                (root / "state.rds").write_bytes(memoryview(self.r_state_))
            (root / "settings.json").write_text(json.dumps(dict(n_factors=self.n_factors, random_state=self.random_state)))
            env = os.environ.copy()
            env.pop("R_HOME", None)  # Let this Rscript select its own R installation.
            if self.r_library_path:
                env["R_LIBS_USER"] = self.r_library_path
            command = [self.rscript_path, "--vanilla", str(Path(__file__).with_name("fsva_exact.R")), operation, tmp]
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"Native exact fSVA {operation} failed:\n{result.stdout[-3000:]}\n{result.stderr[-5000:]}")
            corrected = pd.read_csv(root / "corrected.csv", index_col=0).to_numpy(dtype=float)
            if operation == "fit":
                self.r_state_ = np.fromfile(root / 'state.rds', dtype=np.uint8)
                self.diagnostics_ = json.loads((root / "diagnostics.json").read_text())
            return corrected

    @staticmethod
    def _hash(values):
        return hashlib.sha256(memoryview(np.ascontiguousarray(values, dtype=np.float64))).hexdigest()

    def fit(self, X, metadata=None):
        from omiclass.utils.artifacts import artifact_root, locked, atomic_json, get, put
        root = artifact_root()
        self.__dict__.pop('_artifact_handle', None)
        if root is None:
            return self._fit_uncached(X, metadata)
        import joblib
        # Scope includes the ordered IDs, complete gene schema and permitted
        # biological design only. Outcomes of predicted patients are not read.
        meta = metadata.loc[X.columns, self.design_columns] if metadata is not None else None
        inputs=(tuple(X.index),tuple(X.columns),tuple(self._hash(X.iloc[:,j].to_numpy()) for j in range(X.shape[1])))
        design=(meta.to_json(orient='split'),tuple(map(str,meta.dtypes))) if meta is not None else None
        key = joblib.hash((self.method, self.input_scale, self.n_factors, self.random_state,
                          self.design_columns, inputs, design, self.implementation_identity()), hash_name='sha1')
        path = root / 'fsva-fit-keys' / (key + '.json')
        with locked(path.with_suffix('.lock')):
            if path.is_file():
                handle = json.loads(path.read_text())
                self.__dict__.update(get(handle, mmap=True))
                self._artifact_handle = handle
                return self
            self._fit_uncached(X, metadata)
            self.fitted_implementation_ = self.implementation_identity()
            handle = put(dict(vars(self)), 'fsva-references')
            self._artifact_handle = handle
            atomic_json(path, handle)
        return self

    def _fit_uncached(self, X, metadata=None):
        values = self._matrix(X, fitting=True)
        if metadata is None or not metadata.index.is_unique:
            raise ValueError("Exact fSVA requires unique training metadata indexed by sample")
        meta = metadata.loc[X.columns, self.design_columns]
        if meta.isna().any().any():
            raise ValueError("Missing values in fSVA training biological design")
        self._record(X)
        # Remove only training-constant genes from SVA estimation. They retain
        # their input values in both database correction and new-sample output.
        self.variable_positions_ = np.flatnonzero(np.ptp(values, axis=1) > 0)
        if len(self.variable_positions_) <= self.n_factors:
            raise ValueError("Insufficient variable training genes for exact fSVA")
        corrected = self._run("fit", values[self.variable_positions_], X.columns, meta)
        self.training_corrected_ = values.copy()
        self.training_corrected_[self.variable_positions_] = corrected
        self.training_hashes_ = [self._hash(values[:, j]) for j in range(values.shape[1])]
        return self

    def transform(self, X):
        values = self._matrix(X)
        result = values.copy()
        known = {sample: j for j, sample in enumerate(self.training_samples_)}
        new = []
        for j, sample in enumerate(X.columns):
            if sample in known:
                p = known[sample]
                if self._hash(values[:, j]) != self.training_hashes_[p]:
                    raise ValueError(f"Training sample ID reused with changed expression: {sample}")
                result[:, j] = self.training_corrected_[:, p]
            else:
                new.append(j)
        if new:
            subset = np.ix_(self.variable_positions_, new)
            from omiclass.utils.artifacts import artifact_root, locked, atomic_json, get, put
            root = artifact_root()
            if root is None:
                result[subset] = self._run("transform", values[subset], X.columns[new])
            else:
                result[subset] = self._cached_corrections(values, X.columns, new)
        if not np.isfinite(result).all():
            raise ValueError("Exact fSVA produced nonfinite output")
        return pd.DataFrame(result, index=self.genes_, columns=X.columns)

    def _cached_corrections(self, values, sample_ids, new):
        """One checksummed index per reference, immutable blocks per cache miss.

        A single reference lock serializes overlapping requests. A patient is
        corrected once for that reference/input, not once per scoring request.
        This avoids millions of per-patient JSON/lock files on shared storage.
        """
        import joblib
        from omiclass.utils.artifacts import artifact_root, locked, atomic_json, get, put
        impl = self.implementation_identity()
        if getattr(self, 'fitted_implementation_', impl) != impl:
            raise ValueError('Installed exact-fSVA implementation differs from the fitted reference')
        reference = self.__getstate__()['_artifact_handle']['sha256']
        schema=(reference,impl,tuple(self.genes_),tuple(self.variable_positions_.tolist()),
                self.input_scale,self.n_factors,self.random_state)
        cache_key=joblib.hash(schema,hash_name='sha1')
        # Hash the long gene schema once per request, not once per patient.
        keys=[joblib.hash((cache_key,self._hash(values[:,j])),hash_name='sha1') for j in new]
        path=artifact_root()/'fsva-correction-indices-v1'/(cache_key+'.json')
        def seal(data):
            return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        with locked(path.with_suffix('.lock')):
            if path.is_file():
                index=json.loads(path.read_text());expected=index.pop('content_sha256')
                if seal(index)!=expected or index['reference_sha256']!=reference or index['implementation']!=impl:
                    raise ValueError('Exact-fSVA correction index checksum or reference differs')
            else:
                index=dict(format_version=1,reference_sha256=reference,implementation=impl,entries={},blocks={})
            missing=[];seen=set()
            for i,key in enumerate(keys):
                if key not in index['entries'] and key not in seen:
                    missing.append(i);seen.add(key)
            if missing:
                columns=[new[i] for i in missing]
                adjusted=self._run('transform',values[np.ix_(self.variable_positions_,columns)],sample_ids[columns])
                handle=put(np.ascontiguousarray(adjusted),'fsva-corrected-blocks',pin=False)
                index['blocks'][handle['sha256']]=handle
                for column,i in enumerate(missing):
                    index['entries'][keys[i]]=dict(block=handle['sha256'],column=column)
                atomic_json(path,dict(index,content_sha256=seal(index)))
            arrays={};result=np.empty((len(self.variable_positions_),len(new)),dtype=float)
            for column,key in enumerate(keys):
                entry=index['entries'][key];block=entry['block']
                if block not in arrays:arrays[block]=get(index['blocks'][block],mmap=True,pin=False)
                values_=arrays[block]
                if (values_.ndim!=2 or values_.shape[0]!=len(self.variable_positions_) or
                        not 0<=entry['column']<values_.shape[1]):
                    raise ValueError('Invalid cached exact-fSVA correction block')
                result[:,column]=values_[:,entry['column']]
            if not np.isfinite(result).all():raise ValueError('Nonfinite cached exact-fSVA correction')
            return result
