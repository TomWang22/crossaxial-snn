"""Abhishek's official PAMAP2 extraction (dropna + bandpass/lowpass windows).

Vendored from his `pamap_extraction.py` + `signal_processing_utils.py`.
This is the locked NaN / windowing policy for the hand8 stack going forward.
"""

from __future__ import annotations

from crossaxial_snn.abhishek_extract.pamap_extraction import PAMAPExtractor

__all__ = ["PAMAPExtractor"]
