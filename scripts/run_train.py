#!/usr/bin/env python
"""Training entry point. Run from the repository root:

    python scripts/run_train.py

Weights, out-of-fold predictions, loss and ROC/PR curves, and test predictions are saved in outputs/ by default.
"""
import sys
from pathlib import Path



sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train import cli  # noqa: E402

if __name__ == '__main__':
    cli()
