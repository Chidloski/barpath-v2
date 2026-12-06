"""The comparison figures' helpers, which captures are set aside, and which come out backwards for the camera side."""

import numpy as np

from figures.compare import GRID, grid_shape, rep_curves, resample
from pipeline import lifts
from pipeline.run import DATA, run


def fake(side, flipped, reps):
    per_rep = [{"covered": True, "curve_pipeline": w, "curve_video": v} for w, v in reps] + [{"covered": False}]
    return {"vs_truth": {"axis_flipped": flipped, "camera_side": side, "per_rep": per_rep}}


def test_resample_keeps_the_ends():
    curve = np.column_stack([np.linspace(0, 1, 37), np.linspace(2, 3, 37)])
    out = resample(curve)
    assert out.shape == (len(GRID), 2)
    assert np.allclose(out[[0, -1]], [[0, 2], [1, 3]])


def test_rep_curves_put_both_sources_forwards():
    t = np.linspace(0, 1, 50)
    rep = np.column_stack([0.02 * np.sin(np.pi * t), 0.3 * np.sin(np.pi * t)])  # 2 cm forwards, 30 cm up
    # Filmed from the left, the video's x points backwards, and the scorer flipped the watch to match it.
    for res in (fake("left", True, [(rep * [-1, 1], rep * [-1, 1])] * 2), fake("right", False, [(rep, rep)] * 2)):
        W, V = rep_curves(res)
        assert W.shape == V.shape == (2, len(GRID), 2)  # the uncovered rep is left out
        assert np.allclose(W, resample(rep) * 100)
        assert np.allclose(V, resample(rep) * 100)


def test_grid_fits_every_set():
    for n in range(1, 50):
        rows, cols = grid_shape(n)
        assert rows * cols >= n and (rows - 1) * cols < n


def test_safety_bar_squats_and_the_strapped_deadlift_are_set_aside():
    assert lifts.set_aside("squat_ssb_110x4_1_20260824_131332.csv")
    assert lifts.set_aside("deadlift_160x6_1_20260818_123507.csv")
    assert not lifts.set_aside("deadlift_160x6_1_20260804_104711.csv")
    assert not lifts.set_aside("squat_pause_140x4_1_20260820_131114.csv")
    assert not lifts.set_aside("bench_spoto_95x5_2_20260806_115656.csv")


def test_only_the_two_known_captures_are_backwards_for_the_camera_side():
    """The camera-side sign check runs on every lift; on bench all 9 sets with video pass."""
    backwards = [p.stem for p in sorted((DATA / "raw").glob("*.csv"))
                 if (run(p).get("vs_truth") or {}).get("sign_agrees_with_geometry") is False]
    assert backwards == ["deadlift_160x6_1_20260818_123507", "squat_ssb_110x4_1_20260824_131332"]
