"""Compare 1×1 and 3×3 model inputs on one verified 30 Hz recording window."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from crossaxial_snn.mhealth_encoding import encode_mhealth_inputs
from crossaxial_snn.paths import DatasetTrack, ensure_track_subdir


def main(report_path: Path) -> Path:
    report_path = report_path.resolve()
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    if (report["status"] != "complete"
            or report["purpose"] != "preprocessing verification only"
            or report["preprocessing_spec"]["sample_rate_hz"] != 30):
        raise ValueError("Use a completed report from verify_mhealth_30hz.py")
    archive = report_path.with_name("walking_signals_30hz.npz")
    with archive.open("rb") as stream:
        archive_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if archive_digest != report["example_archive_sha256"]:
            raise ValueError("The saved signal archive does not match its report")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as saved:
            coordinates = saved["encoder_coordinates"]
            key = saved["source_window_key"].tolist()
            sample_rate = saved["sample_rate_hz"].item()
    if (coordinates.shape != (300, 3) or key != report["example_source_window_key"]
            or sample_rate != 30 or key[0] != 7 or key[3] != 4):
        raise ValueError("Expected the verified 300-step walking window of fit subject 7")

    original_planes = encode_mhealth_inputs(coordinates)
    expanded_planes = encode_mhealth_inputs(coordinates, marker_size=3)
    duration = len(coordinates) / sample_rate
    counts = {}
    for name, original, expanded in zip(("XY", "YZ", "XZ"), original_planes, expanded_planes):
        if (np.any(original > expanded)
                or not np.array_equal(original.any(axis=(1, 2, 3)), expanded.any(axis=(1, 2, 3)))
                or not all(np.isin(plane, (0, 2)).all() for plane in (original, expanded))):
            raise ValueError(f"Invalid marker expansion in {name}")
        small, large = int(np.count_nonzero(original)), int(np.count_nonzero(expanded))
        counts[name] = {"1x1": small, "3x3": large}
        print(f"{name}: {small:,} → {large:,} active pixels over {duration:g} s")
    totals = {marker: sum(plane[marker] for plane in counts.values()) for marker in ("1x1", "3x3")}
    output = Path(tempfile.mkdtemp(
        prefix="markers30_subject7_",
        dir=ensure_track_subdir(DatasetTrack.MHEALTH, "verification"),
    ))
    result_path = output / "report.json"
    result_path.write_text(json.dumps({
        "status": "complete", "source_report": str(report_path),
        "source_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "signal_archive_sha256": archive_digest, "source_window_key": key,
        "sample_rate_hz": sample_rate, "duration_s": duration,
        "shape_per_plane": list(original_planes[0].shape), "input_values": [0, 2],
        "active_pixels_per_plane": counts, "active_pixels_total": totals,
        "active_pixels_per_second_total": {m: n / duration for m, n in totals.items()},
    }, indent=2, allow_nan=False) + "\n")
    print("PASS: both markers retain 300 steps, binary occupancy with gain 2, and the same active steps.")
    print(f"Report: {result_path}")
    return result_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Report from verify_mhealth_30hz.py")
    main(parser.parse_args().report)
