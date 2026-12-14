"""Bounded attention must retain full-context math and production routing."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_attention_parity_and_bounded_graph(tmp_path):
    python = ROOT/'resources/runtime/bulkrnabert_cuda_0419/bin/python'
    if not python.exists():
        pytest.skip('Pinned BulkRNABERT interpreter not installed')
    result = subprocess.run([str(python),'-B',str(ROOT/'tests/bulkrnabert_attention_contract.py')],
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
            BRNA_PRECISION_TEST_DIR=str(tmp_path/'native-evidence')),
        capture_output=True,text=True,timeout=180)
    assert result.returncode == 0, result.stdout+'\n'+result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report['status'] == 'passed' and report['attention_cases'] == 9
    assert report['parameter_arrays_identical'] and report['dense_scores_absent']
    assert report['production_routing'] and report['largest_absolute_difference'] < 1e-4
