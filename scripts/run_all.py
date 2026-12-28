"""Reproduce every number in the SAFE-Africa paper.

    python scripts/run_all.py                # full run (~15-30 min on a laptop CPU)
    python scripts/run_all.py --fast         # smoke test: fewer seeds / epochs
    python scripts/run_all.py --refresh      # re-download WDI before running
    python scripts/run_all.py --steps describe tune main
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTHONHASHSEED", "2027")
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from safe_africa import data  # noqa: E402
from safe_africa.experiments import Benchmark  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--steps", nargs="*")
    a = ap.parse_args()
    if a.refresh:
        data.download(force=True)
    Benchmark(fast=a.fast).run(a.steps)
