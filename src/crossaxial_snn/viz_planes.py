"""Synchronized three-panel GIFs for XY / YZ / XZ occupancy frames."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw


def _plane_to_u8(frame: np.ndarray, vmax: float | None = None) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected HxW frame; got {arr.shape}")
    peak = float(arr.max()) if vmax is None else float(vmax)
    if peak <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip(arr / peak, 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def _label_strip(text: str, width: int, height: int = 18) -> Image.Image:
    img = Image.new("L", (width, height), color=0)
    draw = ImageDraw.Draw(img)
    draw.text((4, 2), text, fill=255)
    return img


def _content_bbox(planes: list[np.ndarray], pad: int = 4) -> tuple[int, int, int, int]:
    """Inclusive row/col bounds covering any nonzero cell across planes and time."""
    height, width = planes[0].shape[1:]
    mask = np.zeros((height, width), dtype=bool)
    for plane in planes:
        mask |= np.any(plane > 0, axis=0)
    if not mask.any():
        return 0, height - 1, 0, width - 1
    rows, cols = np.where(mask)
    r0 = max(0, int(rows.min()) - pad)
    r1 = min(height - 1, int(rows.max()) + pad)
    c0 = max(0, int(cols.min()) - pad)
    c1 = min(width - 1, int(cols.max()) + pad)
    return r0, r1, c0, c1


def build_three_plane_gif(
    xy: np.ndarray,
    yz: np.ndarray,
    xz: np.ndarray,
    path: Path | str,
    *,
    mode: str = "exact",
    playback_fps: float = 12.0,
    vmax: float | None = None,
    titles: Sequence[str] = ("XY", "YZ", "XZ"),
    panel_scale: float = 1.0,
    crop_to_content: bool = False,
) -> dict[str, object]:
    """Write a three-panel GIF.

    Parameters
    ----------
    xy, yz, xz :
        Occupancy tensors ``(T, 1, H, W)`` or ``(T, H, W)``.
    mode :
        ``exact`` — frame ``i`` shows only timestep ``i``.
        ``accumulated`` — frame ``i`` shows OR of timesteps ``0..i``.
    playback_fps :
        GIF playback speed; independent of the physical sample rate.
    panel_scale :
        Display resize factor applied after optional crop (``1.0`` = native).
    crop_to_content :
        If True, crop each panel to the union bbox of nonzero cells.
    """
    if mode not in {"exact", "accumulated"}:
        raise ValueError("mode must be 'exact' or 'accumulated'")
    if playback_fps <= 0:
        raise ValueError("playback_fps must be positive")
    if panel_scale <= 0:
        raise ValueError("panel_scale must be positive")

    planes = []
    for name, tensor in zip(titles, (xy, yz, xz)):
        arr = np.asarray(tensor, dtype=np.float64)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 3:
            raise ValueError(f"{name} must be (T,H,W) or (T,1,H,W); got {arr.shape}")
        planes.append(arr)
    t_len = planes[0].shape[0]
    if any(p.shape[0] != t_len for p in planes):
        raise ValueError("all planes must share T")
    src_h, src_w = planes[0].shape[1:]
    if vmax is None:
        vmax = max(float(p.max()) for p in planes) or 1.0

    if crop_to_content:
        r0, r1, c0, c1 = _content_bbox(planes)
        planes = [p[:, r0 : r1 + 1, c0 : c1 + 1] for p in planes]
        crop_box = [r0, r1, c0, c1]
    else:
        crop_box = [0, src_h - 1, 0, src_w - 1]

    height, width = planes[0].shape[1:]
    out_h = max(1, int(round(height * panel_scale)))
    out_w = max(1, int(round(width * panel_scale)))
    label_h = 18
    gap = 4
    canvas_w = out_w * 3 + gap * 2
    canvas_h = out_h + label_h

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / playback_fps))

    running = [np.zeros((height, width), dtype=np.float64) for _ in range(3)]
    first: Image.Image | None = None
    rest: list[Image.Image] = []
    for t in range(t_len):
        canvas = Image.new("L", (canvas_w, canvas_h), color=0)
        x = 0
        for idx, plane in enumerate(planes):
            if mode == "exact":
                view = plane[t]
            else:
                running[idx] = np.maximum(running[idx], plane[t])
                view = running[idx]
            tile = Image.fromarray(_plane_to_u8(view, vmax=vmax), mode="L")
            if (out_h, out_w) != (height, width):
                tile = tile.resize((out_w, out_h), resample=Image.Resampling.NEAREST)
            labeled = Image.new("L", (out_w, out_h + label_h), color=0)
            labeled.paste(_label_strip(f"{titles[idx]} t={t}", out_w, label_h), (0, 0))
            labeled.paste(tile, (0, label_h))
            canvas.paste(labeled, (x, 0))
            x += out_w + gap
        if first is None:
            first = canvas
        else:
            rest.append(canvas)

    assert first is not None
    first.save(
        out,
        save_all=True,
        append_images=rest,
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return {
        "path": str(out),
        "mode": mode,
        "n_frames": t_len,
        "playback_fps": playback_fps,
        "duration_ms_per_frame": duration_ms,
        "panel_size": [out_h, out_w],
        "source_panel_size": [height, width],
        "panel_scale": panel_scale,
        "crop_box_row_col": crop_box,
        "vmax": vmax,
    }
