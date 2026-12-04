"""Fit one MHEALTH epoch and score development subject 9; resume with --resume RUN_DIRECTORY."""

import argparse
from pathlib import Path

from crossaxial_snn.mhealth_training import run_epoch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", type=Path, help="Resume an interrupted MHEALTH run directory")
    continuation.add_argument("--continue-from", type=Path, help="Start the next epoch from a completed run in a new directory")
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument("--raw-xyz", action="store_true", help="Encode raw XYZ without filtering or radial-log")
    input_mode.add_argument("--mean-xyz", action="store_true", help="Add mean raw XYZ to the radial-log SNN readout")
    args = parser.parse_args()
    run_epoch(args.resume, raw_xyz=args.raw_xyz, mean_xyz=args.mean_xyz, continue_from=args.continue_from)
