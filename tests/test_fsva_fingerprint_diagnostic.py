"""Fingerprint diagnostics reproduce, but never relax, the scientific guard."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from tools.diagnose_fsva_fingerprint import collect,compare


def test_diagnostic_reproduces_exact_legacy_fingerprint_without_fitting(monkeypatch):
    from omiclass.batch import fsva
    payload=dict(R='fixture R',external={'BLAS':'fixture'},packages={'sva':'3.50.0'},
                 fsva=['original exact code'],sva=['original fit code'],session=['locale C'])
    calls=[]
    def probe(command,**kwargs):
        calls.append((command,kwargs))
        return SimpleNamespace(stdout=json.dumps(payload),stderr='')
    monkeypatch.setattr(fsva.subprocess,'run',probe)
    fsva._runtime_identity.cache_clear()
    try:
        library=Path(sys.prefix)/'lib/R/library';rscript=Path(sys.executable).parent/'Rscript'
        reference=fsva.FrozenSVA(['label'],rscript_path=rscript,r_library_path=library)
        expected=reference.implementation_identity()
        report=collect(rscript,library)
        assert report['fingerprint']==expected and report['training_executed'] is False and report['guard_changed'] is False
        assert all('R_HOME' not in kwargs['env'] for _,kwargs in calls)
        second=copy.deepcopy(report);second['runtime']['session']=['different locale'];second['fingerprint']='different'
        result=compare(report,second)
        assert result['session_only_difference'] and result['compatibility_approved'] is False
        second['runtime']['fsva']=['different scientific implementation']
        assert 'runtime.fsva' in compare(report,second)['changed_components']
    finally:fsva._runtime_identity.cache_clear()
