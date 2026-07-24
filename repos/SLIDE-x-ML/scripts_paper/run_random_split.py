"""E2 (leakage check): full pipeline with a RANDOM ground-truth split.

Produces reports/<isa>-random, to be compared against the default
FUNCTION-aware run with the paper's 04_rq1_split_ablation.py:

    python 04_rq1_split_ablation.py --run-a <isa> --run-b <isa>-random \
        --label-a function_split --label-b random_split --tag E2

Usage (inside the slidex-ml container):
    python /app/scripts_paper/run_random_split.py arm --profile all
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "/app")

from config.settings import ISAType, TargetType  # noqa: E402
from variants import RandomSplitOrchestrator, run_and_relocate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa")
    parser.add_argument("--profile", default="all")
    parser.add_argument("--target", default=None,
                        help="single target (default: all targets for ISA)")
    parser.add_argument("--gt-fraction", type=float, default=0.15)
    args = parser.parse_args()

    isa = ISAType(args.isa)
    orch = RandomSplitOrchestrator()
    orch.gt_fraction = args.gt_fraction
    target = TargetType(args.target) if args.target else None
    ok = run_and_relocate(orch, isa, args.profile, f"{isa.value}-random",
                          target=target)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
