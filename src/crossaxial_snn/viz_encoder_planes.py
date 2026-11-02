"""Research inspection visuals for one accelerometer window (all three planes).

Renders encoder-faithful Bresenham segments for XY / YZ / XZ:

- Exact-input GIF: frame ``t`` shows only the segment whose destination
  sample index is ``t`` (pen placement at ``t=0``; transition ``t-1→t``
  for ``t≥1``, excluding the start pixel).
- Accumulated GIF: OR of all segments with destination index ``≤ t``.
- Static full-path PNGs and continuous (non-raster) trajectory plots.

Display uses math orientation: image arrays are flipped vertically so
positive vertical-axis g appears toward the top of the figure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from crossaxial_snn.encoder import (
    G_MAX,
    IMAGE_SIZE,
    PLANE_XY,
    PLANE_XZ,
    PLANE_YZ,
    bresenham_line,
    g_to_pixel,
)

LINE_THICKNESS: int = 3
PLANE_ORDER: tuple[tuple[int, str, int, int], ...] = (
    (PLANE_XY, "XY", 0, 1),
    (PLANE_YZ, "YZ", 1, 2),
    (PLANE_XZ, "XZ", 0, 2),
)


def dilate_binary(canvas: np.ndarray, *, thickness: int = LINE_THICKNESS) -> np.ndarray:
    """Expand active pixels symmetrically (Chebyshev ball) for line thickness."""
    if thickness < 1 or thickness % 2 == 0:
        raise ValueError(f"thickness must be odd and >= 1; got {thickness}")
    src = np.asarray(canvas, dtype=np.uint8)
    if src.ndim != 2:
        raise ValueError("canvas must be 2-D")
    if thickness == 1:
        return (src > 0).astype(np.uint8)
    radius = thickness // 2
    active = np.argwhere(src > 0)
    out = np.zeros_like(src, dtype=np.uint8)
    height, width = src.shape
    for r, c in active:
        r0 = max(0, int(r) - radius)
        r1 = min(height, int(r) + radius + 1)
        c0 = max(0, int(c) - radius)
        c1 = min(width, int(c) + radius + 1)
        out[r0:r1, c0:c1] = 1
    return out


def _paint_pixels(
    canvas: np.ndarray,
    pixels: Sequence[tuple[int, int]],
    *,
    thickness: int,
) -> None:
    """Paint ``(x, y)`` encoder pixels into ``canvas[y, x]`` with thickness."""
    if not pixels:
        return
    tmp = np.zeros_like(canvas, dtype=np.uint8)
    for x, y in pixels:
        if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0]:
            tmp[y, x] = 1
    canvas |= dilate_binary(tmp, thickness=thickness)


def _segment_pixels(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Bresenham pixels excluding the start (encoder emission rule)."""
    line = bresenham_line(x0, y0, x1, y1)
    return line[1:]


def build_plane_segment_frames(
    accel_g: np.ndarray,
    *,
    mode: str = "exact",
    thickness: int = LINE_THICKNESS,
    flip_vertical: bool = True,
    g_max: float = G_MAX,
    image_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Build binary frames ``(3, T, H, W)`` for XY, YZ, XZ.

    Parameters
    ----------
    mode :
        ``exact`` — frame ``t`` is only the destination-``t`` segment.
        ``accumulated`` — frame ``t`` ORs all destination indices ``0..t``.
    flip_vertical :
        If True, flip each frame so +vertical g appears toward the top
        (math orientation for display). Pixel coordinates before flip match
        the encoder's ``g_to_pixel`` indices.
    """
    if mode not in {"exact", "accumulated"}:
        raise ValueError("mode must be 'exact' or 'accumulated'")
    accel = np.asarray(accel_g, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError(f"accel must be (T, 3); got {accel.shape}")
    if not np.isfinite(accel).all():
        raise ValueError("accel must be finite")
    t_len = accel.shape[0]
    frames = np.zeros((3, t_len, image_size, image_size), dtype=np.uint8)
    if t_len == 0:
        return frames

    # Temporarily override mapping bounds by scaling into ±g_max via clip in helper.
    # g_to_pixel uses module G_MAX; when g_max differs, map manually.
    def map_axis(values: np.ndarray) -> np.ndarray:
        if g_max == G_MAX and image_size == IMAGE_SIZE:
            return g_to_pixel(values)
        clipped = np.clip(values, -g_max, g_max)
        pix = np.rint((clipped + g_max) / (2.0 * g_max) * (image_size - 1))
        return pix.astype(np.int32).clip(0, image_size - 1)

    traj: list[np.ndarray] = []
    for _pid, _name, ax_u, ax_v in PLANE_ORDER:
        u = map_axis(accel[:, ax_u])
        v = map_axis(accel[:, ax_v])
        traj.append(np.stack([u, v], axis=1))

    exact = np.zeros_like(frames)
    for plane_i in range(3):
        # t=0 pen placement
        x0, y0 = int(traj[plane_i][0, 0]), int(traj[plane_i][0, 1])
        _paint_pixels(exact[plane_i, 0], [(x0, y0)], thickness=thickness)
        for t in range(1, t_len):
            xa, ya = int(traj[plane_i][t - 1, 0]), int(traj[plane_i][t - 1, 1])
            xb, yb = int(traj[plane_i][t, 0]), int(traj[plane_i][t, 1])
            pix = _segment_pixels(xa, ya, xb, yb)
            _paint_pixels(exact[plane_i, t], pix, thickness=thickness)

    if mode == "exact":
        out = exact
    else:
        out = np.zeros_like(exact)
        for plane_i in range(3):
            running = np.zeros((image_size, image_size), dtype=np.uint8)
            for t in range(t_len):
                running |= exact[plane_i, t]
                out[plane_i, t] = running

    if flip_vertical:
        out = out[:, :, ::-1, :].copy()
    return out


def _to_display_u8(frame: np.ndarray) -> np.ndarray:
    return (np.asarray(frame) > 0).astype(np.uint8) * 255


def _label_strip(text: str, width: int, height: int = 18) -> Image.Image:
    img = Image.new("L", (width, height), color=0)
    draw = ImageDraw.Draw(img)
    draw.text((4, 2), text, fill=255)
    return img


def _compose_three_panel(
    panels: Sequence[np.ndarray],
    titles: Sequence[str],
    *,
    timestep: int | None = None,
) -> Image.Image:
    height, width = panels[0].shape
    label_h = 18
    gap = 4
    canvas = Image.new("L", (width * 3 + gap * 2, height + label_h), color=0)
    x = 0
    for title, panel in zip(titles, panels):
        label = title if timestep is None else f"{title} t={timestep}"
        tile = Image.fromarray(_to_display_u8(panel), mode="L")
        labeled = Image.new("L", (width, height + label_h), color=0)
        labeled.paste(_label_strip(label, width, label_h), (0, 0))
        labeled.paste(tile, (0, label_h))
        canvas.paste(labeled, (x, 0))
        x += width + gap
    return canvas


def _save_gif(
    frames_3thw: np.ndarray,
    path: Path,
    *,
    playback_fps: float,
    titles: Sequence[str] = ("XY", "YZ", "XZ"),
) -> dict[str, object]:
    t_len = frames_3thw.shape[1]
    duration_ms = max(1, int(round(1000.0 / playback_fps)))
    first: Image.Image | None = None
    rest: list[Image.Image] = []
    for t in range(t_len):
        img = _compose_three_panel(
            [frames_3thw[0, t], frames_3thw[1, t], frames_3thw[2, t]],
            titles,
            timestep=t,
        )
        if first is None:
            first = img
        else:
            rest.append(img)
    assert first is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    first.save(
        path,
        save_all=True,
        append_images=rest,
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return {
        "path": str(path),
        "n_frames": t_len,
        "playback_fps": playback_fps,
        "duration_ms_per_frame": duration_ms,
        "panel_size": [int(frames_3thw.shape[2]), int(frames_3thw.shape[3])],
    }


def _save_png(frame: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_display_u8(frame), mode="L").save(path)


def _plot_timeseries(accel_g: np.ndarray, path: Path, *, sample_rate_hz: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(accel_g.shape[0], dtype=np.float64) / float(sample_rate_hz)
    fig, ax = plt.subplots(figsize=(9.0, 3.6), dpi=120)
    ax.plot(t, accel_g[:, 0], color="#dddddd", lw=1.4, label="X")
    ax.plot(t, accel_g[:, 1], color="#aaaaaa", lw=1.4, label="Y")
    ax.plot(t, accel_g[:, 2], color="#ffffff", lw=1.4, label="Z")
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.set_xlabel("Time (s)", color="white")
    ax.set_ylabel("Acceleration (g)", color="white")
    ax.set_title("X / Y / Z vs time", color="white")
    ax.legend(facecolor="black", edgecolor="white", labelcolor="white")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_continuous_trajectories(accel_g: np.ndarray, path: Path, *, g_max: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = (("XY", 0, 1, "X (g)", "Y (g)"), ("YZ", 1, 2, "Y (g)", "Z (g)"), ("XZ", 0, 2, "X (g)", "Z (g)"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), dpi=120)
    for ax, (title, i, j, xlab, ylab) in zip(axes, pairs):
        ax.set_facecolor("black")
        ax.plot(accel_g[:, i], accel_g[:, j], color="white", lw=1.2)
        ax.set_xlim(-g_max, g_max)
        ax.set_ylim(-g_max, g_max)
        ax.set_aspect("equal")
        ax.set_xlabel(xlab, color="white")
        ax.set_ylabel(ylab, color="white")
        ax.set_title(title, color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("white")
        ax.axhline(0.0, color="0.35", lw=0.6)
        ax.axvline(0.0, color="0.35", lw=0.6)
    fig.patch.set_facecolor("black")
    fig.suptitle("Continuous trajectories (pre-raster)", color="white", y=1.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def render_window_visualizations(
    accel_g: np.ndarray,
    out_dir: Path | str,
    *,
    metadata: Mapping[str, object] | None = None,
    playback_fps: float = 12.0,
    thickness: int = LINE_THICKNESS,
    g_max: float = G_MAX,
    write_gifs: bool = True,
    gif_max_timesteps: int | None = None,
    sample_rate_hz: float | None = None,
) -> dict[str, object]:
    """Write exact/accumulated GIFs, static rasters, timeseries, and metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    accel = np.asarray(accel_g, dtype=np.float64)
    meta_in = dict(metadata or {})
    rate = float(sample_rate_hz if sample_rate_hz is not None else meta_in.get("sample_rate_hz", 100.0))

    exact = build_plane_segment_frames(
        accel, mode="exact", thickness=thickness, flip_vertical=True, g_max=g_max
    )
    accum = build_plane_segment_frames(
        accel, mode="accumulated", thickness=thickness, flip_vertical=True, g_max=g_max
    )

    gif_exact_meta: dict[str, object] = {}
    gif_accum_meta: dict[str, object] = {}
    if write_gifs:
        n_gif = exact.shape[1]
        if gif_max_timesteps is not None and gif_max_timesteps > 0:
            n_gif = min(n_gif, int(gif_max_timesteps))
        gif_exact_meta = _save_gif(
            exact[:, :n_gif],
            out / "gif_exact_3panel.gif",
            playback_fps=playback_fps,
        )
        gif_accum_meta = _save_gif(
            accum[:, :n_gif],
            out / "gif_accumulated_3panel.gif",
            playback_fps=playback_fps,
        )
        gif_exact_meta["gif_timesteps_written"] = n_gif
        gif_accum_meta["gif_timesteps_written"] = n_gif

    # Full accumulated static planes (last frame)
    full = accum[:, -1] if accum.shape[1] else np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    _save_png(full[0], out / "xy_full.png")
    _save_png(full[1], out / "yz_full.png")
    _save_png(full[2], out / "xz_full.png")
    _compose_three_panel([full[0], full[1], full[2]], ("XY", "YZ", "XZ")).save(
        out / "planes_full_3panel.png"
    )

    _plot_timeseries(accel, out / "timeseries_xyz.png", sample_rate_hz=rate)
    _plot_continuous_trajectories(
        accel, out / "continuous_trajectories_3panel.png", g_max=g_max
    )

    payload = {
        **meta_in,
        "n_timesteps": int(accel.shape[0]),
        "duration_s": float(accel.shape[0]) / rate if rate else None,
        "sample_rate_hz": rate,
        "g_max": g_max,
        "image_size": IMAGE_SIZE,
        "line_thickness": thickness,
        "acceleration_units": meta_in.get("units", "g"),
        "plane_order": ["XY", "YZ", "XZ"],
        "exact_input_frame_convention": (
            "destination_timestep: frame t shows encoder emissions whose "
            "event.t == t (pen at t=0; Bresenham t-1→t excluding start for t≥1)"
        ),
        "display_orientation": "math_style_positive_vertical_up (np.flipud for display)",
        "no_sample_markers": True,
        "background": "black",
        "active_pixels": "white",
        "gif_exact": gif_exact_meta,
        "gif_accumulated": gif_accum_meta,
        "modes": {
            "gif_exact_3panel.gif": "current_segment_only",
            "gif_accumulated_3panel.gif": "accumulated_trace",
        },
    }
    (out / "metadata.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload
