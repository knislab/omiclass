#!/usr/bin/env python3
"""Run this task through the existing Omiclass implementation."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_runner import main

from tools.old_stacking_launch_guard import guarded_main

if __name__ == "__main__":
    raise SystemExit(guarded_main(main, 'covid/gse156063', 'cpu'))
