#!/usr/bin/env python
"""Evaluation entry point. Run from the repository root:

    python scripts/run_evaluate.py
    python scripts/run_evaluate.py --test-manual ... --test-bert ... --weights ... --scalers ...

See --help or src/evaluate.py for available arguments.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import cli  # noqa: E402

if __name__ == '__main__':
    cli()
