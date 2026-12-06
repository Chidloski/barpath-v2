"""The pipeline, step by step, for one capture."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import correct, lifts, load, project, score, segment
from .motion import world_motion

DATA = Path(__file__).resolve().parents[1] / "data"


def run(path, tracked_dir=DATA / "tracked"):
    path = Path(path)
    lift = lifts.lift_of(path) # extracts lift type based off of filename
    log = load.load_log(path)
    result = {"path": str(path), "lift": lift, "log": log, "notes": [], "blocked": [],
              "warnings": load.check_log(log), "expected_reps": lifts.expected_reps(path)}

    # 1. World frame and double integration, with Core Motion's attitude as reported.
    # converting to a rotation and back makes each quaternion be unit length
    quat = Rotation.from_quat(log["quat"], scalar_first=True).as_quat(scalar_first=True) 
    velocity, position = world_motion(log, quat)

    # 2. Floor impacts and rep boundaries.
    # Only deadlifts hit the floor; on bench a re-rack can look like an impact.
    impacts = segment.impact_anchors(log) if lift == "deadlift" else []
    bounds = segment.rep_bounds(log, velocity[:, 2], position, impacts)
    result.update(impacts=impacts, bounds=bounds)
    for k, (a, b) in enumerate(bounds, start=1):
        if load.clipped_samples(log["accel"][a:b]):
            result["warnings"].append(f"rep {k}: accelerometer clipped")
    # With 3+ impacts every rep ends at one; with fewer, the reps come from lobes and might miss the landing.
    if lift == "deadlift" and len(impacts) < 3:
        for k in segment.reps_without_impact(bounds, impacts):
            result["warnings"].append(f"rep {k}: no floor impact inside it, so it may not be the lift")
    if result["expected_reps"] is not None and len(bounds) != result["expected_reps"]:
        result["notes"].append(f"found {len(bounds)} reps, filename says {result['expected_reps']}")

    # 3. Drift tilt: refit the attitude so the reps line up, then integrate again.
    offset = lifts.WRIST_OFFSET_M[lift]
    beta, tilt = np.zeros(3), {"fitted": False}
    # given the assumption that the path of each rep looks the same, we can try and find a tilt rate that
    # minimises the rms of the residuals (distance between rep and the average rep)
    # -> This can only run with multiple reps otherwise average is exactly the rep and there is no residual
    if bounds:
        beta, tilt = correct.fit_drift_tilt(log, bounds, offset)
        if tilt.get("capped"):  # never on the captures so far: the largest fitted is about half the cap
            result["warnings"].append(
                f"drift tilt fitted at {np.rad2deg(tilt['fitted_rate']):.3f} deg/s, capped at "
                f"{np.rad2deg(tilt['max_rate']):.3f}: the drift is only partly corrected")
        if tilt["fitted"] and np.any(beta):
            quat = correct.tilt_quat(quat, log["t"], beta, tilt["anchor_t"])
            velocity, position = world_motion(log, quat)
    result.update(drift_tilt=beta, drift_tilt_info=tilt, quat=quat, velocity=velocity, position=position)

    # 4. From the watch to the bar, then detrend each rep.
    bar = correct.apply_offset(position, quat, offset) # barpath for the whole capture, still with lots of drift
    # applying a quadratic detrend to x,y on bench and squat
    # -> Because we have the assumption that velocity is the same at the start and end of reps
    # -> Enforcing this assumption becomes a quadratic detrend in position
    # can't currently use this on deadlift prbably because the impact at the bottom means errors aren't as smooth
    quad = lifts.QUAD_AXES.get(lift, ())
    reps = correct.detrend_set(bar, bounds, log["t"], velocity=velocity if quad else None, quad_axes=quad)
    result.update(bar_position=bar, reps=reps, quad_axes=quad or None)
    result["rep_rom_m"] = [float(r[:, 2].max() - r[:, 2].min()) for r in reps] # get total vertical rom per rep
    result["warnings"] += lifts.rom_warnings(lift, result["rep_rom_m"])

    # 5. Display axis and the 2-D path per rep.
    if reps:
        # pca is a backup axis that finds the direction taht x and y vary in the most
        # ratio gives the variance along divided by variance across (high means clear line, 1 a round blob)
        # excursion gives total distance covered along the line
        pca_axis, ratio, excursion = project.principal_axis(reps)
        pca_used = False
        try:
            # axis however can be told from the watch's attitude
            # e.g in bench the fore-aft axis is given by the screen vector rotated about 23deg around the forearm
            # -> we prefer the attitude-given axis as this is based off of anatomy/real-world
            axis = project.fore_aft_axis(quat, bounds, lifts.FORE_AFT_ANGLE_DEG[lift])
        except ValueError as e:
            result["notes"].append(f"display axis fell back to max variance: {e}")
            axis, pca_used = pca_axis, True
        # the ratio is only checked if the PCA axis is used; a spread over 20 cm in any direction is drift
        reasons = project.confidence_reasons(ratio, excursion, len(reps), pca_used)
        result.update(axis=axis, axis_ratio=ratio, excursion=excursion, pca_axis_used=pca_used,
                      planar=project.project_to_plane(reps, axis),
                      confidence_reasons=reasons, confident=not reasons)
    else:
        result["blocked"].append("no reps to project")

    if len(reps) >= 2:
        result["dispersion"] = score.dispersion(reps)

    # 6. Score against the video, if there's a track.
    track_csv = score.find_track(path, tracked_dir)
    if track_csv is None:
        result["notes"].append("no video track")
    else:
        try:
            result["vs_truth"] = score.vs_truth(result, score.read_track(track_csv))
        except ValueError as e:
            result["blocked"].append(f"vs video: {e}")
    return result


def summary(result):
    log = result["log"]
    lines = [Path(result["path"]).name,
             f"  {len(log['t'])} samples, {log['t'][-1]:.1f} s at {log['fs']:.1f} Hz"]
    lines += [f"  WARNING  {w}" for w in result["warnings"]]

    want = result["expected_reps"]
    lines.append(f"  reps {len(result['bounds'])}" + (f" / {want} expected" if want else "")
                 + f", floor impacts {len(result['impacts'])}")
    if "axis_ratio" in result:
        axis = f"PCA (ratio {result['axis_ratio']:.1f})" if result["pca_axis_used"] else "attitude"
        lines.append(f"  fore-aft axis from {axis}, horizontal spread {result['excursion'] * 100:.1f} cm"
                     + ("" if result["confident"] else "  (low confidence)"))
        lines += [f"    {why}" for why in result["confidence_reasons"]]
    if "dispersion" in result:
        d = result["dispersion"]
        lines.append(f"  rep-to-rep spread: horizontal {d['horizontal_rms']:.1f} cm, vertical {d['vertical_rms']:.1f} cm")

    v = result.get("vs_truth")
    if v:
        sync = f"{v['sync_method']}" + (f", {v['sync_rms_ms']:.0f} ms rms" if np.isfinite(v["sync_rms_ms"]) else "")
        lines.append(f"  vs video ({v['n_compared']}/{v['n_reps']} reps, sync by {sync})")
        if v.get("sync_unchecked"):
            lines.append(f"    NOTE  sync not checked against the rep bottoms ({v['sync_unchecked']}), "
                         "so it could be a whole rep out")
        lines.append(f"    horizontal {v['pipeline_h_rms']:.1f} cm rms (max {v['pipeline_h_max']:.1f}), "
                     f"vertical {v['pipeline_v_rms']:.1f} cm rms (max {v['pipeline_v_max']:.1f})")
        lines.append(f"    shape only (curves slid to overlap best): horizontal {v['shape_h_rms']:.1f} cm rms, "
                     f"vertical {v['shape_v_rms']:.1f} cm rms")
        lines.append(f"    flat-line null {v['null_h_rms']:.1f} cm: pipeline beats it {v['beats_null']:.2f}x; "
                     f"before detrend {v['raw_h_rms']:.0f} cm")
        if v["axis_flipped"]:
            lines.append("    fore-aft sign flipped to match the video")
        if v["sign_agrees_with_geometry"] is False:
            lines.append(f"    WARNING  fore-aft is backwards for a camera on the {v['camera_side']}; "
                         "the horizontal score above hides it")
        lines += [f"    VIDEO {w}" for w in v["video_rom_warnings"]]
    lines += [f"  NOTE  {n}" for n in result["notes"]]
    lines += [f"  BLOCKED  {b}" for b in result["blocked"]]
    return "\n".join(lines)
