"""Cross-axial SNN research package."""

from crossaxial_snn.encoder import (
    EVENT_DTYPE,
    G_MAX,
    IMAGE_SIZE,
    PLANE_XY,
    PLANE_XZ,
    PLANE_YZ,
    encode_window,
    g_to_pixel,
)
from crossaxial_snn.events_to_frames import (
    events_batch_to_occupancy_frames,
    events_to_occupancy_frames,
    peak_memory_bytes,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EVENT_DTYPE",
    "G_MAX",
    "IMAGE_SIZE",
    "PLANE_XY",
    "PLANE_YZ",
    "PLANE_XZ",
    "encode_window",
    "g_to_pixel",
    "events_to_occupancy_frames",
    "events_batch_to_occupancy_frames",
    "peak_memory_bytes",
]
