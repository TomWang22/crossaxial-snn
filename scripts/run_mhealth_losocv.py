"""Fit, freeze and evaluate the five-fold MHEALTH baseline."""

import argparse

from crossaxial_snn.mhealth_losocv import run_experiment, run_pilot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot", help="Profile four fit windows of subject 7 on CPU")
    fit = commands.add_parser("fit", help="Fit and validate one fold, or resume it")
    fit.add_argument("--run", required=True, help="Reuse the same run ID for all five folds")
    fit.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    test = commands.add_parser("test", help="Freeze all five checkpoints, score and aggregate")
    test.add_argument("--run", required=True, help="Run ID from the five fit commands")
    args = parser.parse_args()
    if args.command == "pilot":
        path = run_pilot()
    else:
        path = run_experiment(args.run, fold_number=getattr(args, "fold", None))
    print(f"Report: {path}", flush=True)
