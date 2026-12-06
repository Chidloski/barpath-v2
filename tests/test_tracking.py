"""Re-track one clip and check it matches its saved track (about two minutes).

Skipped when the video isn't on disk (videos aren't in git).
"""

from pathlib import Path

import numpy as np
import pytest

from pipeline.score import read_track
from video_tracking import bar_path

ROOT = Path(__file__).resolve().parents[1]
CLIP = "bench_90x4_20260824_l"


def test_retrack_matches_saved():
    video = ROOT / "data/video" / f"{CLIP}.mov"
    if not video.exists():
        pytest.skip("video not on disk")
    saved = read_track(ROOT / "data/tracked" / f"{CLIP}.csv")
    path = bar_path(video)
    for key in ("t", "x", "height", "x_raw", "height_raw", "residual_px", "n_markers", "rejected"):
        assert np.allclose(path[key], saved[key], rtol=0, atol=1e-9, equal_nan=True), key
    assert path["camera_side"] == saved["camera_side"]
    assert path["n_rejected"] == saved["n_rejected"]
