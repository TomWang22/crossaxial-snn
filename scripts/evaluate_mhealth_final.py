"""Evaluate one frozen MHEALTH checkpoint on the reserved final participant."""

import argparse
from pathlib import Path

from crossaxial_snn.mhealth_evaluation import run_final_evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Selected completed development checkpoint.pt; repeat the same command after interruption")
    args = parser.parse_args()
    run_final_evaluation(args.checkpoint)
