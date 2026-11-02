#!/usr/bin/env python3
"""Extract the PAMAP2 UCI zip into data/raw/pamap2/.

Default source:
  ~/Downloads/pamap2+physical+activity+monitoring (1).zip

Usage (from repo root):

  python scripts/setup_pamap2.py
  python scripts/setup_pamap2.py --zip /path/to/pamap2.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from crossaxial_snn.paths import DatasetTrack, TrackPathError, track_raw_data_root

DEFAULT_ZIP = Path.home() / "Downloads" / "pamap2+physical+activity+monitoring (1).zip"
DEST = track_raw_data_root(DatasetTrack.PAMAP2)


def _assert_pamap2_raw_dest(dest: Path) -> Path:
    """Require extract destination under the PAMAP2 raw-data track root."""
    root = track_raw_data_root(DatasetTrack.PAMAP2).resolve()
    resolved = dest.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise TrackPathError(
            f"PAMAP2 extract dest {resolved} must stay under {root}"
        ) from exc
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    dest = _assert_pamap2_raw_dest(args.dest)
    if not args.zip.is_file():
        raise SystemExit(f"PAMAP2 zip not found: {args.zip}")
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "PAMAP2_Dataset" / "Protocol" / "subject101.dat"
    if marker.is_file():
        print(f"Already extracted: {marker}")
        return
    with zipfile.ZipFile(args.zip) as outer:
        names = outer.namelist()
        nested = next((n for n in names if n.endswith("PAMAP2_Dataset.zip")), None)
        if nested is None:
            raise SystemExit(f"No PAMAP2_Dataset.zip inside {args.zip}")
        nested_bytes = outer.read(nested)
    nested_path = dest / "_PAMAP2_Dataset.zip"
    nested_path.write_bytes(nested_bytes)
    with zipfile.ZipFile(nested_path) as inner:
        inner.extractall(dest)
    nested_path.unlink(missing_ok=True)
    if not marker.is_file():
        raise SystemExit(f"Extract finished but missing {marker}")
    print(f"Extracted Protocol data under {dest / 'PAMAP2_Dataset'}")


if __name__ == "__main__":
    main()
