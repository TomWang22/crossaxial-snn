"""Create original 50 Hz GIFs for saved final10 cycling errors and controls."""

import argparse

from crossaxial_snn.mhealth_error_inspection import inspect_final_errors


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    inspect_final_errors()
