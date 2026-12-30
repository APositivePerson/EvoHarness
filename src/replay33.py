"""Bypass all cached physics and score the sealed programs with the frozen simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
from data33 import magni, install
from rsi33.core import simulate, program
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Include ETH/UCY after local import")
    args = parser.parse_args()
    magni()
    if args.all:
        install("ethucy_test", "runs/real21/ethucy_test.npz")
    jobs, expected = [], []
    for (i, p), y in verify().items():
        if args.all or i//10000 == 42:
            jobs.append((i, 3, program(json.loads(p))))
            expected.append(y)
    assert len(jobs) > 0
    with ProcessPoolExecutor(int(os.getenv("WORKERS", 4))) as workers:
        for job, truth, result in zip(jobs, expected, workers.map(simulate, jobs, chunksize=8)):
            if result != truth:
                raise ValueError((job, result, truth))
    print("PASS", len(jobs), "uncached paired MuJoCo simulations",
          "(all)" if args.all else "(MAGNI only)")


if __name__ == "__main__":
    main()
