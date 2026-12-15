"""Isolation and upstream compatibility contracts for the native installer."""
import importlib
import importlib.util
import json
import io
from pathlib import Path
import sys

import pytest
from pydantic import BaseModel

from omiclass.features.bulkrnabert_runtime import pydantic_compatibility
from omiclass.utils import native


def test_pydantic_adapter_is_scoped_and_does_not_edit_assets(tmp_path, monkeypatch):
    package = tmp_path / 'multiomics_open_research'
    package.mkdir()
    (package / '__init__.py').write_text('')
    source = package / 'config.py'
    original = ('from pydantic.main import BaseModel\n'
                'from pydantic import root_validator\n'
                'class Config(BaseModel):\n'
                '    x: int\n'
                '    @root_validator\n'
                '    def check(cls, values):\n'
                '        if values["x"] < 0: raise ValueError("negative")\n'
                '        return values\n')
    source.write_text(original)
    monkeypatch.syspath_prepend(str(tmp_path))
    previous = {k: v for k, v in sys.modules.items() if k.startswith('multiomics_open_research')}
    for name in previous:
        monkeypatch.delitem(sys.modules, name)
    before = tuple(sys.meta_path)
    try:
        with pydantic_compatibility(tmp_path):
            module = importlib.import_module('multiomics_open_research.config')
            assert module.Config(x='2').x == 2
            with pytest.raises(ValueError, match='negative'):
                module.Config(x=-1)
            assert module.BaseModel is not BaseModel
        assert tuple(sys.meta_path) == before
        assert importlib.import_module('pydantic').BaseModel is BaseModel
        assert source.read_text() == original
        assert not list(package.rglob('*.pyc'))
    finally:
        for name in list(sys.modules):
            if name.startswith('multiomics_open_research'):
                sys.modules.pop(name)
        sys.modules.update(previous)


def test_managed_settings_and_explicit_asset_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv('OMICLASS_MODELS_ROOT',raising=False)
    config = tmp_path / 'native.json'
    config.write_text(json.dumps(dict(format_version=1, models_root=str(tmp_path / 'models'),
                                     bert_python=str(tmp_path / 'bert/bin/python'))))
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG', str(config))
    from omiclass.config.schema import BulkFormerCfg, CellFMCfg, BulkRNABertCfg
    assert BulkFormerCfg().root_dir == tmp_path / 'models/BulkFormer'
    assert CellFMCfg().vendor_dir is None
    assert CellFMCfg().root_dir == tmp_path / 'models/CellFM/CellFM-torch'
    assert BulkRNABertCfg().python_executable == tmp_path / 'bert/bin/python'
    assert BulkFormerCfg(root_dir='explicit').root_dir == Path('explicit')
    monkeypatch.setenv('OMICLASS_MODELS_ROOT', str(tmp_path / 'override'))
    assert BulkFormerCfg().root_dir == tmp_path / 'override/BulkFormer'


def test_no_laboratory_environment_discovery(tmp_path, monkeypatch):
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG', str(tmp_path / 'absent.json'))
    monkeypatch.delenv('OMICLASS_BULKRNABERT_BASE_PYTHON', raising=False)
    assert native.bert_python() == Path(sys.executable).absolute()
    assert native.settings() == {}


def test_managed_r_rejects_inherited_external_home(tmp_path, monkeypatch):
    config = tmp_path / 'native.json'
    config.write_text('{"format_version":1}')
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG', str(config))
    monkeypatch.setenv('R_HOME', str(tmp_path / 'other/R'))
    with pytest.raises(RuntimeError, match='outside'):
        native.configure_r()


def test_managed_r_cannot_silently_use_inherited_libraries(tmp_path, monkeypatch):
    config = tmp_path / 'native.json'
    config.write_text('{"format_version":1}')
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG', str(config))
    monkeypatch.delenv('R_HOME', raising=False)
    for name in ['R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE', 'R_PROFILE_USER', 'R_ENVIRON_USER']:
        monkeypatch.setenv(name, str(tmp_path / 'foreign'))
    native.configure_r()
    for name in ['R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE']:
        assert native.os.environ[name] == str(Path(sys.prefix) / 'lib/R/library')
    assert native.os.environ['R_PROFILE_USER'] == '/dev/null'
    assert native.os.environ['R_ENVIRON_USER'] == '/dev/null'


def installer_module():
    path=Path(__file__).resolve().parents[1]/'tools/install_native.py'
    spec=importlib.util.spec_from_file_location('native_installer_test',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_installer_scrubs_inherited_runtime_settings(tmp_path,monkeypatch):
    for name in ['PYTHONPATH','R_HOME','R_LIBS_USER','LD_LIBRARY_PATH','LD_PRELOAD',
                 'CONDA_PREFIX','MAMBA_ROOT_PREFIX','MAMBA_RC_FILES',
                 'OMICLASS_BULKRNABERT_PYTHON','JAX_ENABLE_X64','XLA_FLAGS']:
        monkeypatch.setenv(name,'foreign-runtime')
    env=installer_module().clean_environment(tmp_path)
    for name in ['PYTHONPATH','R_HOME','R_LIBS_USER','LD_LIBRARY_PATH','LD_PRELOAD',
                 'CONDA_PREFIX','MAMBA_ROOT_PREFIX','MAMBA_RC_FILES',
                 'OMICLASS_BULKRNABERT_PYTHON','JAX_ENABLE_X64','XLA_FLAGS']:
        assert name not in env
    assert env['PYTHONNOUSERSITE']=='1'
    assert env['PIP_CONFIG_FILE']==str(Path('/dev/null'))


def test_source_staging_never_copies_external_assets(tmp_path,monkeypatch):
    module=installer_module()
    root=tmp_path/'checkout';root.mkdir()
    for name in ['omiclass','omiclass_runtime']:
        (root/name/'data').mkdir(parents=True)
        (root/name/'data/module.py').write_text('x=1\n')
        (root/name/'data/annotation.csv').write_text('external,data\n')
        (root/name/'data/weights.pt').write_bytes(b'not source')
    for name in ['api.py','README.md','setup.py','setup.cfg','pyproject.toml']:
        (root/name).write_text('fixture\n')
    monkeypatch.setattr(module,'ROOT',root)
    destination=tmp_path/'staged'
    module.stage_source(destination)
    assert (destination/'omiclass/data/module.py').is_file()
    assert not list(destination.rglob('*.csv'))
    assert not list(destination.rglob('*.pt'))


def test_native_fsva_default_does_not_inherit_foreign_r_library(tmp_path,monkeypatch):
    from omiclass.batch.fsva import FrozenSVA
    config=tmp_path/'native.json';config.write_text('{"format_version":1}')
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG',str(config))
    monkeypatch.setenv('R_LIBS_USER',str(tmp_path/'foreign-library'))
    ref=FrozenSVA(['target'],rscript_path=tmp_path/'Rscript')
    assert ref.r_library_path==str((Path(sys.prefix)/'lib/R/library').resolve())
    explicit=FrozenSVA(['target'],rscript_path=tmp_path/'Rscript',r_library_path=tmp_path/'explicit-library')
    assert explicit.r_library_path==str((tmp_path/'explicit-library').resolve())


def test_bert_cuda_reexec_keeps_own_libraries_and_restores_precision_scopes(tmp_path,monkeypatch):
    from omiclass.features import bulkrnabert_runtime as runtime
    purelib=tmp_path/'site-packages';library=purelib/'nvidia/cublas/lib';library.mkdir(parents=True)
    monkeypatch.setattr(runtime.sysconfig,'get_path',lambda name:str(purelib))
    monkeypatch.setenv('LD_LIBRARY_PATH','/foreign/cuda')
    monkeypatch.setenv('OMICLASS_BULKRNABERT_BOOTSTRAPPED','1')
    monkeypatch.delenv('OMICLASS_BULKRNABERT_CUDA_LIBS',raising=False)
    observed={}
    def execute(python,args,env):
        observed.update(python=python,args=args,env=env)
        raise RuntimeError('test reexec')
    monkeypatch.setattr(runtime.os,'execve',execute)
    with pytest.raises(RuntimeError,match='test reexec'):
        runtime.prepare_cuda_libraries('gpu')
    env=observed['env']
    assert env['LD_LIBRARY_PATH']==str(library)+':/foreign/cuda'
    assert observed['args'][1:3]==['-I','-B']
    assert 'OMICLASS_BULKRNABERT_BOOTSTRAPPED' not in env
    monkeypatch.setenv('OMICLASS_BULKRNABERT_CUDA_LIBS',str(library))
    monkeypatch.setenv('LD_LIBRARY_PATH',env['LD_LIBRARY_PATH'])
    runtime.prepare_cuda_libraries('gpu')  # Already configured: do not loop.
    runtime.prepare_cuda_libraries('cpu')


def test_private_bootstrap_isolates_constructor_and_recovers_partial_prefix(tmp_path, monkeypatch):
    module = installer_module()
    monkeypatch.setattr(module.shutil, 'which', lambda name: None)
    script = (b'#!/bin/sh\nset -eu\n'
              b'test "${CONDARC+x}" != x\ntest "${CONDA_SOLVER+x}" != x\n'
              b'test ! -e "$3"\nmkdir -p "$3/bin"\ntouch "$3/bin/conda"\n')
    (tmp_path/'miniforge.sh').write_bytes(script)
    monkeypatch.setattr(module, 'BOOTSTRAP_SHA256', module.digest(tmp_path/'miniforge.sh'))
    prefix = tmp_path/'installer'; prefix.mkdir(); (prefix/'incomplete').touch()
    env = module.clean_environment(tmp_path)
    assert module.choose_conda(None,tmp_path,env) == str(prefix/'bin/conda')
    assert not (prefix/'incomplete').exists()
    assert env['CONDARC'] == '/dev/null'  # Subsequent Conda stays isolated.


def test_interrupted_bootstrap_download_never_publishes_partial_installer(tmp_path, monkeypatch):
    module = installer_module()
    monkeypatch.setattr(module.shutil, 'which', lambda name: None)
    class Interrupted(io.BytesIO):
        def read(self, size=-1):
            if self.tell(): raise OSError('interrupted download')
            return super().read(4)
    monkeypatch.setattr(module.urllib.request,'urlopen',lambda *a,**k: Interrupted(b'partial'))
    with pytest.raises(OSError,match='interrupted download'):
        module.choose_conda(None,tmp_path,module.clean_environment(tmp_path))
    assert not (tmp_path/'miniforge.sh').exists()
    assert (tmp_path/'miniforge.sh.part').read_bytes() == b'part'


def test_failed_framework_refresh_persists_stage_invalidation(tmp_path, monkeypatch):
    module = installer_module()
    checkout = tmp_path/'checkout'; (checkout/'installation').mkdir(parents=True)
    (checkout/'environment.yml').write_text('dependencies: []\n')
    (checkout/'installation/requirements-native.txt').write_text('')
    monkeypatch.setattr(module,'ROOT',checkout)
    prefix = tmp_path/'prefix'; work = tmp_path/'.prefix-install'; work.mkdir()
    (work/'source').mkdir(); (work/'conda-explicit.txt').write_text('@EXPLICIT\n')
    state = dict(prefix=str(prefix),specification={str(p.relative_to(checkout)):module.digest(p)
        for p in [checkout/'environment.yml',checkout/'installation/requirements-native.txt']},
        completed=['conda','pip','framework','assets','pip-check'],status='installed')
    manifest = work/'installation.json';manifest.write_text(json.dumps(state))
    monkeypatch.setattr(module,'choose_conda',lambda *a:'/not-executed/conda')
    def interrupted(destination):raise RuntimeError('interrupted source copy')
    monkeypatch.setattr(module,'stage_source',interrupted)
    with pytest.raises(RuntimeError,match='interrupted source copy'):
        module.main(['--prefix',str(prefix),'--resume','--refresh-framework'])
    saved = json.loads(manifest.read_text())
    assert saved['status']=='installing'
    assert 'framework' not in saved['completed'] and 'pip-check' not in saved['completed']
