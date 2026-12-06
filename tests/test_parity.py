"""v2 must reproduce v1's outputs on every capture.

tests/reference/ holds v1's outputs (made from the v1 repo at commit 3f30bd0, branch
h52-screen-normal-sign, on 2026-12-01). Rep boundaries and impacts must match exactly; numbers to 1e-9 m or
1e-6 cm. If a difference is deliberate, list it in DELIBERATE with the reason.

One difference covers two whole lifts. The detrend parabola was on world x on bench only in v1; in v2 it is on x and
y, on bench and squat. So bench world y, squat world x and y, and the numbers made from them are not compared;
everything else on both lifts still is.

The deadlift video sync also changed (see DEADLIFT_SYNC), so the deadlift scores against video aren't compared either.
Their reps, paths and corrections still are.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import run

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "tests/reference/v1_reference.json").read_text())
ARRAYS = np.load(ROOT / "tests/reference/v1_reference_paths.npz")
METHODS = {"floor impacts matched to video landings": "impacts",
           "vertical cross-correlation, whole-rep ambiguity permitted": "correlation"}

# capture name -> reason. test_reps.py checks the rep counts of these.
DELIBERATE = {"squat_140x4_2_20260813_112425": "v1 found 2 of the 4 reps; v2 finds all 4",
              "squat_170x1_20260820_125503": "v1 found 2 reps in this single; v2 finds the 1 real one",
              "deadlift_210x1_20260815_132206": "v1 found 2 reps in this single, neither right; v2 finds 1, also wrong"}

# What the parabola changes, by lift: the scores not compared, and the world axes that are.
HORIZONTAL = {"pipeline_h_rms", "pipeline_h_max", "closed_h_rms", "beats_null", "reps_disagreeing_on_sign"}
# The deadlift sync changed (landings at floor contact, not 5 cm; no clock-rate slope), so every number that lines the
# video up with the watch differs, and so can which reps the video fully covers. Their per-rep results aren't compared.
DEADLIFT_SYNC = {"n_compared", "reps_disagreeing_on_sign", "sync_offset", "sync_rms_ms", "beats_null", "pipeline_h_rms",
                 "pipeline_v_rms", "pipeline_h_max", "pipeline_v_max", "raw_h_rms", "closed_h_rms", "null_h_rms",
                 "video_rom_cm", "video_fore_aft_cm"}
NOT_COMPARED = {"bench": HORIZONTAL | {"sign_agrees_with_geometry"},  # v1 didn't check the sign on bench; v2 does
                "squat": HORIZONTAL | {"axis_flipped", "sign_agrees_with_geometry", "raw_h_rms"},  # sign can flip
                "deadlift": DEADLIFT_SYNC}
WORLD_AXES = {"bench": [0, 2], "squat": [2]}

# Their tracks were of another set's video, so v2 has none for them.
TRACK_REMOVED = {"deadlift_170x4_3_20260808_122936": "was deadlift_160x4_2's video",
                 "bench_spoto_80x5_2_20260820_134112": "was bench_spoto_80x5_1's video"}

# Their tracks were re-cleaned with v2's glitch rule (tests/test_clean.py), so the numbers made from the track alone
# differ from v1's. (squat_170x1_20260813 was too, but as a single it isn't scored.)
RECLEANED = {"deadlift_160x5_2_20260815_134017", "deadlift_180x3_20260825_120706"}
VIDEO_ONLY = {"video_rom_cm", "video_fore_aft_cm", "video_top_residual_cm"}


@pytest.fixture(scope="module", params=REF, ids=lambda r: r["capture"])
def pair(request):
    ref = request.param
    if ref["capture"] in DELIBERATE:
        pytest.skip(DELIBERATE[ref["capture"]])
    return ref, run(ROOT / "data/raw" / f"{ref['capture']}.csv")


def test_reps(pair):
    ref, res = pair
    assert len(res["bounds"]) == ref["n_reps"]
    assert [list(b) for b in res["bounds"]] == ref["bounds_idx"]
    # v2 only looks for floor impacts on deadlifts; v1 also took two bench re-racks for them.
    assert res["impacts"] == (ref["impacts_idx"] if res["lift"] == "deadlift" else [])
    assert np.allclose([100 * r for r in res["rep_rom_m"]], ref["rep_rom_cm"], atol=1e-5)


def test_corrections(pair):
    ref, res = pair
    assert np.allclose(np.rad2deg(res["drift_tilt"]), ref["drift_tilt_deg_s"], rtol=1e-9, atol=1e-12)
    assert res["drift_tilt_info"]["fitted"] == ref["drift_tilt_fitted"]
    if res["lift"] != "squat":
        assert (res["quad_axes"] is None) == (ref["quad_axes"] is None)


def test_paths(pair):
    ref, res = pair
    if ref["axis"] is None:
        assert "axis" not in res
        return
    assert np.allclose(res["axis"], ref["axis"], rtol=1e-9, atol=1e-12)
    changed = res["lift"] in WORLD_AXES
    if not changed:
        assert res["axis_ratio"] == pytest.approx(ref["axis_ratio"], rel=1e-9)
    # Not compared: v2 checks the ratio only when the PCA axis is used, and has no lower limit on the spread.
    planar_cols, rep_cols = ([1], WORLD_AXES[res["lift"]]) if changed else ([0, 1], [0, 1, 2])
    for k, (planar, rep) in enumerate(zip(res["planar"], res["reps"])):
        want_planar, want_rep = ARRAYS[f"{ref['capture']}__planar_{k}"], ARRAYS[f"{ref['capture']}__rep3d_{k}"]
        assert np.allclose(planar[:, planar_cols], want_planar[:, planar_cols], rtol=1e-9, atol=1e-9)
        assert np.allclose(rep[:, rep_cols], want_rep[:, rep_cols], rtol=1e-9, atol=1e-9)


def test_vs_video(pair):
    ref, res = pair
    want, got = ref["vs_truth"], res.get("vs_truth")
    if ref["capture"] in TRACK_REMOVED:
        assert got is None and "no video track" in res["notes"]
        return
    assert (got is None) == (want is None)
    assert bool(res["blocked"]) == bool(ref["blocked"])
    if want is None:
        return

    skipped = NOT_COMPARED.get(res["lift"], set()) | (VIDEO_ONLY if ref["capture"] in RECLEANED else set())
    assert got["sync_method"] == METHODS[want["sync_method"]]
    for key in ("n_reps", "n_compared", "axis_flipped", "reps_disagreeing_on_sign", "sign_agrees_with_geometry"):
        if key in skipped:
            continue
        assert got[key] == want[key], key
    for key in ("sync_offset", "sync_rms_ms", "beats_null"):  # v2 has no clock-rate slope: both clocks count seconds
        if key in skipped:
            continue
        if want[key] is None:  # NaN in v1
            assert not np.isfinite(got[key]), key
            continue
        # v1's correlation offset was watch minus video; v2's is video minus watch, as for impacts.
        sign = -1 if key == "sync_offset" and got["sync_method"] == "correlation" else 1
        assert got[key] == pytest.approx(sign * want[key], rel=1e-9, abs=1e-9), key
    for key in ("pipeline_h_rms", "pipeline_v_rms", "pipeline_h_max", "pipeline_v_max", "raw_h_rms",
                "closed_h_rms", "null_h_rms", "video_rom_cm", "video_fore_aft_cm", "video_top_residual_cm"):
        if key in skipped:
            continue
        assert got[key] == pytest.approx(want[key], abs=1e-6), key

    if res["lift"] == "deadlift":
        return  # synced differently: see DEADLIFT_SYNC
    for g, w in zip(got["per_rep"], want["per_rep"], strict=True):
        assert g["covered"] == w["covered"]
        for key in ("pipeline_h_rms", "pipeline_v_rms", "null_h_rms", "closed_h_rms", "video_rom_cm",
                    "video_fore_aft_cm"):
            if w["covered"] and key not in skipped:
                assert g[key] == pytest.approx(w[key], abs=1e-6), key
        if w["covered"]:
            assert np.allclose(g["curve_video"], ARRAYS[f"{ref['capture']}__video_{w['rep']}"], atol=1e-9)
