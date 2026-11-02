#!/usr/bin/env python3
"""Print MHEALTH track layout and scaffold status (Sergey). No training."""

from __future__ import annotations

import json

from crossaxial_snn.datasets.mhealth import MHealthDataError, mhealth_track_layout, resolve_mhealth_root
from crossaxial_snn.paths import DatasetTrack, track_output_root


def main() -> None:
    layout = mhealth_track_layout()
    status = {
        "track": DatasetTrack.MHEALTH.value,
        "raw_root": str(layout.raw_root),
        "config_root": str(layout.config_root),
        "docs_root": str(layout.docs_root),
        "output_root": str(layout.output_root),
        "verification_root": str(layout.verification_root),
        "experiments_root": str(layout.experiments_root),
        "isolated_from_pamap2": str(track_output_root(DatasetTrack.PAMAP2)),
        "data_status": "missing_or_empty",
        "note": "Scaffold only. Shared encoder/SNN imported from crossaxial_snn; not copied.",
    }
    try:
        resolve_mhealth_root()
        status["data_status"] = "present_but_loader_unimplemented"
    except MHealthDataError as exc:
        status["data_error"] = str(exc)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
