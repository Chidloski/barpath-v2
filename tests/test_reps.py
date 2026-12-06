"""The number of reps found matches the filename on every capture.

A right count isn't always a right rep: in deadlift_210x1 the one rep found is the rebound after the landing, not the
lift (20.6-24.7 s by the video). The pipeline warns about that one, since its rep has no floor impact inside it.
"""

from pathlib import Path

import pytest

from pipeline import lifts, load, run, segment
from pipeline.motion import world_motion

RAW = sorted((Path(__file__).resolve().parents[1] / "data/raw").glob("*.csv"))
NO_IMPACT = "no floor impact inside it"


@pytest.mark.parametrize("path", RAW, ids=lambda p: p.stem)
def test_rep_count(path):
    log = load.load_log(path)
    velocity, position = world_motion(log, log["quat"])
    impacts = segment.impact_anchors(log) if lifts.lift_of(path) == "deadlift" else []
    bounds = segment.rep_bounds(log, velocity[:, 2], position, impacts)
    assert len(bounds) == lifts.expected_reps(path)


def test_only_the_rebound_rep_lacks_an_impact():
    """The landing is 7 samples before deadlift_210x1's rep starts, and 6 before deadlift_200x1's ends."""
    warned = [p.stem for p in RAW if lifts.lift_of(p) == "deadlift"
              and any(NO_IMPACT in w for w in run(p)["warnings"])]
    assert warned == ["deadlift_210x1_20260815_132206"]


def test_reps_without_impact():
    assert segment.reps_without_impact([(0, 10), (10, 20), (20, 30)], [9, 25]) == [2]
    assert segment.reps_without_impact([(5, 10)], [4, 10]) == [1]  # stop is exclusive


def test_readmit_needs_height_as_well_as_uprightness():
    """No capture has a small but upright lobe, so these are made up. Lobe 1 is small, lobe 4 is full size."""
    areas = [0.65, 0.10, 0.70, 0.60, 0.55]
    lobes = [segment.Lobe(peak=100 * k + 50, start=100 * k, stop=100 * k + 100, area=a) for k, a in enumerate(areas)]
    upright = {lobe.start: 20.0 for lobe in lobes}
    chosen = [lobes[0], lobes[2], lobes[3]]
    assert segment.readmit(lobes, range(5), chosen, upright) == [lobes[0], lobes[2], lobes[3], lobes[4]]
