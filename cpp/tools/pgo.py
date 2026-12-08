#!/usr/bin/env python3
"""Compatibility entry point for the modular PGO training Command."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/common/optimization/pgo/train.py"), run_name="__main__")
