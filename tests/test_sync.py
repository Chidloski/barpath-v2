"""The deadlift clock sync: where a landing is, and refusing bad fits. No capture on disk trips these limits, so the
events are made up."""

from pathlib import Path

import numpy as np
import pytest

from pipeline import run
from pipeline.score import impact_sync, video_landings

RAW = Path(__file__).resolve().parents[1] / "data/raw"


def fake(landings, impacts):
    """A video track whose plates touch down at `landings`, and a watch log with floor impacts at `impacts` (s)."""
    t = np.arange(0.0, 60.0, 1 / 30)
    height = np.full(len(t), 0.5)
    for x in landings:
        height[(t >= x) & (t < x + 0.5)] = 0.0
    log = {"t": np.arange(0.0, 60.0, 0.01)}
    return log, {"t": t, "height": height}, [int(round(x * 100)) for x in impacts]


def test_good_sync():
    fit = impact_sync(*fake([20, 25, 31], [18, 23, 29]))
    assert fit["offset"] == pytest.approx(2.0, abs=0.1)  # video minus watch


def test_uneven_events_are_refused():
    with pytest.raises(ValueError, match="ms rms"):
        impact_sync(*fake([20, 25, 31, 36], [18, 23, 30, 34]))


def test_two_events_can_still_be_refused():
    """With the clock rate fixed, two events that aren't the same two leave a large miss (here 500 ms)."""
    with pytest.raises(ValueError, match="ms rms"):
        impact_sync(*fake([20, 25], [18, 24]))


def test_landing_is_where_the_bar_stops():
    """The bar falls at 0.6 m/s, passes 5 cm a frame early, and stops 1.2 cm up at 15 s; it never reaches 0, and
    the lower point in the bounce after it is ignored."""
    t = np.arange(600) / 30.0
    height = np.where(t < 15.0, np.minimum(0.5, 0.012 + 0.6 * (15.0 - t)), 0.012)
    height[(t > 15.05) & (t < 15.08)] = 0.025
    height[(t > 15.09) & (t < 15.11)] = 0.004
    assert video_landings({"t": t, "height": height}).tolist() == [15.0]


def test_only_the_two_rep_bench_is_synced_unchecked():
    """The bottoms check needs 3 reps. Every other bench and squat set with video is checked."""
    unchecked = {}
    for path in sorted(RAW.glob("*.csv")):
        if path.name.startswith("deadlift"):
            continue
        v = run(path).get("vs_truth")
        if v and v["sync_unchecked"]:
            unchecked[path.stem] = v["sync_unchecked"]
    assert unchecked == {"bench_pause_105x2_20260824_135702": "only 2 reps, needs 3"}
