"""E3 (feature ablation): full pipeline with ENGINEERED features added.

The default full-pipeline trains on the static code descriptors only; this
variant augments the dataset with the engineered features (Halstead-derived,
complexity ratios, operator/control-flow/type features) before training.
Produces reports/<isa>-engineered, to be compared against the default run:

    python 04_rq1_split_ablation.py --run-a <isa> --run-b <isa>-engineered \
        --label-a static_only --label-b static_plus_engineered --tag E3

Usage (inside the slidex-ml container):
    python /app/scripts_paper/run_feature_ablation.py arm --profile all
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "/app")

from config.settings import ISAType, TargetType  # noqa: E402
from variants import EngineeredFeaturesOrchestrator, run_and_relocate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa")
    parser.add_argument("--profile", default="all")
    parser.add_argument("--target", default=None,
                        help="single target (default: all targets for ISA)")
    args = parser.parse_args()

    isa = ISAType(args.isa)
    target = TargetType(args.target) if args.target else None
    ok = run_and_relocate(EngineeredFeaturesOrchestrator(), isa, args.profile,
                          f"{isa.value}-engineered", target=target)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
