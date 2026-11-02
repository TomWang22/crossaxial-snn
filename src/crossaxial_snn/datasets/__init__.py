"""Dataset-specific loaders (PAMAP2, MHEALTH, …)."""

from crossaxial_snn.datasets.mhealth import MHealthDataError, load_mhealth
from crossaxial_snn.datasets.pamap2 import (
    PROTOCOL_ACTIVITY_IDS,
    Pamap2LoadError,
    Pamap2SensorSpec,
    load_pamap2_protocol,
)

__all__ = [
    "PROTOCOL_ACTIVITY_IDS",
    "Pamap2LoadError",
    "Pamap2SensorSpec",
    "load_pamap2_protocol",
    "MHealthDataError",
    "load_mhealth",
]
