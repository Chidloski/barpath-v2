"""Glitches: short runs of frames that leave the path and come back, which the jump rule alone misses or spreads."""

from pathlib import Path

import numpy as np
import pytest

from pipeline.score import read_track
from video_tracking import clean

TRACKED = Path(__file__).resolve().parents[1] / "data/tracked"
FPS = 30.0
# the only glitches in the saved tracks; every other frame the rule could take, such as a deadlift landing, it leaves
GLITCHES = {"deadlift_160x5_2_20260815": [1108],
            "deadlift_180x3_20260825": [364, 376],
            "squat_170x1_20260813": [419, 420, 421, 432]}


def rep():
    """Two 3 s reps at 30 fps: 50 cm up and down, drifting 2 cm fore-aft, with no fit error.
    (Long enough that two jumps are under 2% of frames, so clean doesn't condemn the track.)"""
    t = np.arange(180) / FPS
    h = 0.25 * (1 - np.cos(2 * np.pi * t / 3.0))
    return t, 0.02 * np.sin(2 * np.pi * t / 3.0), h, np.zeros(len(t))


def test_a_glitch_too_slow_for_the_jump_rule_is_caught():
    t, x, h, resid = rep()
    h = h.copy()
    h[44:46] += 0.16  # 16 cm for two frames at the top: in and out at 4.8 m/s, under the 5 m/s jump rule
    bad, jump = clean.bad_frames(t, x, h, resid)
    assert not jump.any()
    assert np.nonzero(bad)[0].tolist() == [44, 45]


def test_a_longer_glitch_is_removed_not_spread():
    t, x, h, resid = rep()
    true_h, h = h, h.copy()
    h[30:33] += 0.25  # 25 cm for three frames: the jump rule takes 30 and the good frame 33, and keeps 31 and 32
    out = clean.clean({"t": t, "x": x, "height": h, "residual_px": resid, "m_per_px_t": np.ones(len(t))})
    assert np.nonzero(out["rejected"])[0].tolist() == [30, 31, 32, 33]
    assert np.abs(out["height"] - true_h).max() < 0.005


@pytest.fixture(scope="module")
def saved():
    out = {}
    for f in sorted(TRACKED.glob("*.csv")):
        tr = read_track(f)
        x, h, resid_cm = tr["x_raw"], tr["height_raw"], tr["residual_px"] * tr["m_per_px_t"] * 100.0
        bad, jump = clean.bad_frames(tr["t"], x, h, resid_cm)
        missing = ~(np.isfinite(x) & np.isfinite(h))
        out[f.stem] = (tr, bad, bad & ~(missing | jump | (resid_cm > clean.MAX_RESID_CM)))
    return out


def test_only_the_known_glitches_are_found(saved):
    found = {name: np.nonzero(glitch)[0].tolist() for name, (_, _, glitch) in saved.items() if glitch.any()}
    assert found == GLITCHES


def test_every_saved_track_rejects_what_clean_rejects(saved):
    for name, (tr, bad, _) in saved.items():
        assert np.array_equal(tr["rejected"] > 0, bad), name
        assert tr["n_rejected"] == bad.sum(), name
