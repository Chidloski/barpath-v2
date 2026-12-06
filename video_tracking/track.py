"""Bar path from a video: find and follow the sticker circle, convert to metres, clean, save."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import clean, follow, seed
from .detect import detect_clip

# Plate diameter per lift (m). The stickers sit on a circle 2 cm smaller.
PLATE_M = {"bench": 0.425, "squat": 0.45, "deadlift": 0.425}
STICKER_CIRCLE_M = {lift: d - 0.020 for lift, d in PLATE_M.items()}

# Vertical range of motion per lift (m), used to score candidate tracks.
ROM_M = {"bench": (0.24, 0.31), "squat": (0.61, 0.68), "deadlift": (0.53, 0.61)}

# Where the camera usually stands. An "l" or "r" token in the filename overrides it.
CAMERA_SIDE = {"deadlift": "left", "bench": "right", "squat": "right"}
SIDE_TOKENS = {"l": "left", "r": "right"}

COLUMNS = ("t", "x", "height", "x_raw", "height_raw", "rejected", "n_markers", "residual_px", "m_per_px_t")
HEADER_NUMBERS = ("fps", "m_per_px", "travel_m", "plate_radius_px", "sticker_radius_m",
                  "conditioned", "condemned", "n_rejected")


def camera_side(video):
    tokens = Path(video).stem.split("_")
    for token in tokens:
        if token in SIDE_TOKENS:
            return SIDE_TOKENS[token]
    return CAMERA_SIDE[tokens[0]]


def bar_path(video, cache_dir=None):
    """Track the plate's stickers through a video. Returns a dict of per-frame arrays and scalars.

    x is fore-aft and height is vertical, in metres, image x and y scaled by
    the known sticker-circle size.
    """
    video = Path(video)
    lift = video.stem.split("_")[0]
    circle_m, rom = STICKER_CIRCLE_M[lift], ROM_M[lift]
    dets, fps, shape = detect_clip(video, cache_dir)

    def scored(cand, n_starts):
        trk = follow.track_clip(dets, shape, cand, n_starts)
        return seed.score_track(trk, (circle_m / 2.0) / cand["r"], rom), seed.ring_blob(dets, cand), cand, trk

    # Track every candidate circle cheaply, then the best three properly.
    first = seed.prefer_sticker_ring([scored(c, 2) for c in seed.candidates(dets, shape)])
    if not first:
        raise ValueError(f"{video.name}: no sticker circle found")
    redone = [scored(cand, 6) for _, _, cand, _ in first[:3]]
    _, _, cand, trk = seed.prefer_sticker_ring(redone)[0]

    ok = np.array([t is not None for t in trk])
    if not ok.any():
        raise ValueError(f"{video.name}: the sticker circle was never tracked")
    n = len(trk)
    m_per_px = (circle_m / 2.0) / cand["r"]
    cy = np.array([t["cy"] if t else np.nan for t in trk])
    cx = np.array([t["cx"] if t else np.nan for t in trk])
    lo, hi = np.nanpercentile(cy, [1, 99])
    travel_m = float((hi - lo) * m_per_px)

    path = {
        "lift": lift,
        "camera_side": camera_side(video),
        "t": np.arange(n) / fps,
        "x": (cx - np.nanmedian(cx)) * m_per_px,
        "height": (np.nanmax(cy) - cy) * m_per_px,  # image y points down
        "residual_px": np.array([t["rms"] if t else np.nan for t in trk]),
        "n_markers": np.array([len(t["slots"]) if t else 0 for t in trk], dtype=float),
        "m_per_px_t": np.full(n, m_per_px),
        "fps": fps,
        "m_per_px": m_per_px,
        "travel_m": travel_m,
        "coverage": float(ok.mean()),
        "plate_radius_px": cand["r"],
        "sticker_radius_m": 0.5 * circle_m,
        # Far outside the lift's range: probably something other than the bar.
        "implausible": travel_m < 0.6 * rom[0] or travel_m > 1.5 * rom[1],
    }
    return clean.clean(path, video.name)


def write_track(path, video, dest):
    lines = [f"# video = {Path(video).name}",
             f"# generated = {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}",
             f"# lift = {path['lift']}",
             f"# camera_side = {path['camera_side']}"]
    lines += [f"# {k} = {float(path[k]):.12g}" for k in HEADER_NUMBERS]
    lines.append(",".join(COLUMNS))
    data = np.column_stack([np.asarray(path[c], dtype=float) for c in COLUMNS])
    lines += [",".join(f"{v:.12g}" for v in row) for row in data]
    Path(dest).write_text("\n".join(lines) + "\n")
