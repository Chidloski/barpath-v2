"""Score the reconstruction against the bar path tracked from video.

The video track for each capture lives in data/tracked/ (made by video_tracking).
The video and watch clocks are synced one of two ways:
- deadlift: floor impacts in the IMU matched to landings in the video;
- bench and squat: cross-correlating vertical velocity, checked against the
  steadiest moment of each rep, near the bottom (the correlation can be out by a whole rep).
Either way, offset is video time minus watch time, in seconds.
"""

from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from . import lifts
from .correct import detrend_rep
from .project import principal_axis
from .segment import dwell_instants

SIDE_TOKENS = {"l": "left", "r": "right"}  # optional last token of a track name
TEXT_KEYS = {"video", "tracker", "commit", "generated", "lift", "camera_side"}  # other header values are numbers

MAX_IMPACT_RMS_MS = 50.0  # good deadlift syncs are 15 ms or less; a wrong pairing is 148 ms or more; a frame is 33 ms
SYNC_FS = 200.0
SYNC_BAND = (0.15, 5.0)
SYNC_MAX_LAG_S = 11.75
MIN_OVERLAP_S = 2.0
MIN_OVERLAP_REPS = 3.0
WIDEN_FACTOR = 1.6
STABLE_LAG_S = 0.25
RIVAL_FRAC = 0.70
RIVAL_GUARD_S = 0.4
PERIOD_TOL = 0.15
LANDMARK_MIN_REPS = 3
LANDMARK_TOL_REPS = 0.25
TOP_FRAC = 0.15


# ---- tracks ----------------------------------------------------------------

def find_track(capture, tracked_dir):
    """The tracked CSV whose name the capture's name starts with (longest match)."""
    stem = Path(capture).stem
    hits = []
    for f in Path(tracked_dir).glob("*.csv"):
        head, _, last = f.stem.rpartition("_")
        key = head if head and last in SIDE_TOKENS else f.stem # drop the side suffix
        if stem.startswith(key):
            hits.append((len(key), f))
    return max(hits)[1] if hits else None


def read_track(path):
    """Read a tracked CSV: '# key = value' header lines, then columns."""
    track, n_header = {}, 0
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                names = [c.strip() for c in line.split(",")]
                break
            n_header += 1
            key, _, value = (s.strip() for s in line[1:].partition("="))
            track[key] = value if key in TEXT_KEYS else float(value)
    data = np.loadtxt(path, delimiter=",", skiprows=n_header + 1, ndmin=2)
    for i, name in enumerate(names):
        track[name] = data[:, i]
    return track


def top_residual_cm(track):
    """The tracker's median fit error near the top of the lift, in cm."""
    h, r = track["height"], track["residual_px"]
    ok = np.isfinite(h) & np.isfinite(r)
    if not ok.any():
        return float("nan")
    top = np.nanmax(h[ok])
    near = ok & (h > top - TOP_FRAC * (top - np.nanmin(h[ok])))
    return float(np.nanmedian((r * track["m_per_px_t"] * 100.0)[near])) if near.any() else float("nan")


def smooth(y, n):
    """Moving average with gaps filled and the ends padded."""
    ok = np.isfinite(y)
    filled = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    pad = n // 2
    padded = np.r_[np.full(pad, filled[0]), filled, np.full(pad, filled[-1])] # keeps the end from sagging
    return np.convolve(padded, np.ones(n) / n, mode="valid")


# ---- deadlift sync: impacts and landings ---------------------------------------

def video_landings(track, floor_m=0.05, refractory_s=1.5, skip_s=10.0, settle_s=0.6):
    """Times the plates touch down: the bar comes within floor_m of the floor, then stops going down.

    The IMU impact is the moment of contact. The 5 cm crossing comes before it (the bar falls at 1.3-1.9 m/s), a
    median of one frame on the deadlifts, so on its own it put the video about 33 ms early. The bar never has to
    reach exactly 0: it may rest a little above it, and a bounce after the first stop is ignored.
    """
    t, h = track["t"], track["height"]
    low = h < floor_m
    crossings = []
    for i in range(1, len(h)):
        if low[i] and not low[i - 1] and t[i] > skip_s:
            if not crossings or t[i] - t[crossings[-1]] > refractory_s:
                crossings.append(i)
    out = []
    for i in crossings:
        # step on while the bar is still going down; the frame where it stops is the contact
        end = min(int(np.searchsorted(t, t[i] + settle_s)), len(h))
        j = i
        while j + 1 < end and np.isfinite(h[j + 1]) and h[j + 1] < h[j]:
            j += 1
        out.append(float(t[j]))
    return np.array(out)


def impact_sync(log, track, impacts):
    """Offset (video minus watch) from landings and impacts paired in order: the mean of video - watch time.

    The two clocks run at the same rate: both count real seconds, to within tens of parts per million. So there is
    no slope to fit. A fitted one came out up to 0.5% from 1, which was noise, and with 2 or 3 events a line fits
    any pairing exactly. With the rate fixed, a wrong pairing shows up as a large rms (148 ms or more on every
    deadlift, against 15 ms or less for the right one).
    """
    video = video_landings(track)
    imu = np.array([float(log["t"][k]) for k in impacts])
    n = min(len(video), len(imu))
    if n < 2:
        raise ValueError(f"cannot sync: {len(video)} video landings against {len(imu)} IMU impacts, need 2 of each")
    gap = video[:n] - imu[:n]
    offset = float(gap.mean())
    rms_ms = float(np.sqrt(((gap - offset) ** 2).mean()) * 1000)
    if rms_ms > MAX_IMPACT_RMS_MS:
        raise ValueError(f"sync refused: impacts and landings fit to {rms_ms:.0f} ms rms, "
                         f"limit {MAX_IMPACT_RMS_MS:.0f}")
    return {"method": "impacts", "offset": offset, "rms_ms": rms_ms, "t_imu": track["t"] - offset}


# ---- bench and squat sync: correlation, checked by the bottoms ----------------------

def band(y):
    lo, hi = SYNC_BAND
    b, a = butter(2, [lo / (SYNC_FS / 2), hi / (SYNC_FS / 2)], btype="band")
    return filtfilt(b, a, y)


def correlation_sync(track, log, velocity_z, cadence_s):
    """Video-to-IMU lag that best correlates the two vertical velocities. The lag is what is added to video
    time to get watch time, so the offset returned is minus the lag.

    Lags a whole rep apart look alike, so the search widens until the peak stops
    moving, and any rival peak must sit a whole number of reps from the best one.
    """
    if not np.isfinite(cadence_s) or cadence_s <= 0:
        raise ValueError("correlation sync needs 2+ reps to know the rep period")

    t_v = track["t"]
    ok = np.isfinite(track["height"])
    if ok.sum() < 100:
        raise ValueError("the video track is too sparse to correlate")

    # make two comparable belocity signals at 200Hz
    lo, hi = float(t_v[ok][0]), float(t_v[ok][-1])
    grid = np.arange(lo, hi, 1.0 / SYNC_FS)
    v_video = band(np.gradient(np.interp(grid, t_v[ok], smooth(track["height"], 9)[ok]), grid))
    t_i = np.arange(float(log["t"][0]), float(log["t"][-1]), 1.0 / SYNC_FS)
    v_imu = band(np.interp(t_i, log["t"], velocity_z))
    need = max(MIN_OVERLAP_S, MIN_OVERLAP_REPS * cadence_s) # minimum overlap time for a lag to count

    # how well each tried lag matches the curve
    def sweep(half_width):
        lags = np.arange(-half_width, half_width, 1.0 / SYNC_FS)
        curve = np.full(len(lags), np.nan)
        for j, lag in enumerate(lags):
            g = grid + lag
            m = (g >= t_i[0]) & (g <= t_i[-1]) # keep only the relabelled times landing within the watch recording
            if m.sum() < need * SYNC_FS:
                continue
            a = v_video[m] - v_video[m].mean() # velocity over the overlap subtract mean
            b = np.interp(g[m], t_i, v_imu) # wacth velocity at the exact same times with its mean subtracted
            b = b - b.mean()
            curve[j] = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12) # compute correlation
        return lags, curve

    # it can only lag by enough that keeps enough valid video to compare to watch recording
    reach = max(abs(t_i[0] - hi), abs(t_i[-1] - lo)) - need
    half, widened = SYNC_MAX_LAG_S, False
    while True:
        lags, curve = sweep(half)
        if not np.isfinite(curve).any():
            raise ValueError("no lag gives enough overlap to correlate")
        pk = int(np.nanargmax(curve))
        corr, lag = float(curve[pk]), float(lags[pk])

        # A peak within one rep of the edge may be the rival of one outside: widen.
        if abs(lag) + cadence_s > half:
            if half >= reach:
                raise ValueError(f"correlation peak at {lag:+.2f} s is against the edge of the search")
            half = min(half * WIDEN_FACTOR, reach)
            widened = True
            continue

        # After widening, check the peak stays put when widened once more.
        if not widened or half >= reach:
            break
        lags2, curve2 = sweep(min(half * WIDEN_FACTOR, reach))
        if not np.isfinite(curve2).any():
            break
        lag2 = float(lags2[int(np.nanargmax(curve2))])
        if abs(lag2 - lag) <= STABLE_LAG_S:
            break
        raise ValueError(f"correlation peak moved from {lag:+.2f} s to {lag2:+.2f} s when the search widened")

    # checks for rivals to the offset
    # -> doesn't check within 0.4s of main peak, anything at least 70% as good is a rival
    for i in range(1, len(curve) - 1):
        if not np.isfinite(curve[i]) or abs(lags[i] - lag) <= RIVAL_GUARD_S:
            continue
        if curve[i] >= curve[i - 1] and curve[i] >= curve[i + 1] and curve[i] >= RIVAL_FRAC * corr:
            # if not a whole number of reps away, something else matches nearly as well so we refuse
            reps_away = (lags[i] - lag) / cadence_s
            if abs(reps_away - round(reps_away)) > PERIOD_TOL:
                raise ValueError(f"a rival lag at {lags[i]:+.2f} s is {reps_away:+.2f} rep periods away")

    return {"method": "correlation", "offset": -lag, "corr": corr,
            "rms_ms": float("nan"), "t_imu": track["t"] + lag,
            "lags": lags, "curve": curve}


def video_bottoms(track, expected):
    """Times of the lowest bar position in each rep, tuned to find `expected` of them."""
    h, t = track["height"], track["t"]
    ok = np.isfinite(h)
    if ok.sum() < 10:
        return np.empty(0)
    h = np.interp(np.arange(len(h)), np.flatnonzero(ok), h[ok])
    fps = float(track.get("fps") or 30.0)
    win = max(3, int(round(0.15 * fps)) | 1)
    sm = np.convolve(h, np.ones(win) / win, mode="same") # smooth with 0.15s moving average
    span = float(np.ptp(sm))
    if span <= 0:
        return np.empty(0)

    best = None
    # tune until we get the expected count, first requiring 60% of span and lowering to 10%
    for prom in np.linspace(0.60, 0.10, 60):
        # peaks must be at least 0.8s apart with quite high prominence
        idx = find_peaks(-sm, prominence=prom * span, distance=max(1, int(0.8 * fps)))[0]
        if len(idx) == expected:
            best = idx
            break
        if best is None or abs(len(idx) - expected) < abs(len(best) - expected):
            best = idx
    return t[best] if len(best) else np.empty(0)


def bottoms_offset(track, log, bounds):
    """Clock offset (video minus watch) from matching the IMU's steadiest moment in each rep with the video's
    bottoms. The two aren't the same moment (see dwell_instants), so this is only good for catching a whole-rep
    slip, not for timing."""
    if len(bounds) < LANDMARK_MIN_REPS:
        return None
    imu = dwell_instants(log, bounds)
    video = video_bottoms(track, expected=len(bounds))
    if len(imu) != len(video) or len(imu) < LANDMARK_MIN_REPS:
        return None
    return float(np.mean(video - np.array([float(log["t"][k]) for k in imu])))


def sync(result, track):
    log, bounds = result["log"], result["bounds"]
    if result["lift"] == "deadlift":
        return impact_sync(log, track, result["impacts"])

    starts = [float(log["t"][a]) for a, _ in bounds]
    cadence = float(np.median(np.diff(starts))) if len(starts) > 1 else np.nan
    fit = correlation_sync(track, log, result["velocity"][:, 2], cadence)
    landmark = bottoms_offset(track, log, bounds)
    if landmark is None:
        # Nothing has ruled out the correlation being a whole rep out, so say why.
        fit["unchecked"] = (f"only {len(bounds)} reps, needs {LANDMARK_MIN_REPS}" if len(bounds) < LANDMARK_MIN_REPS
                            else "the video's rep bottoms couldn't be paired with the reps")
    else:
        off_by = abs(landmark - fit["offset"]) / max(cadence, 1e-9)
        if off_by > LANDMARK_TOL_REPS:
            raise ValueError(f"sync refused: correlation and rep bottoms disagree by {off_by:.2f} rep periods")
    return fit


# ---- the comparison ------------------------------------------------------------

def vs_truth(result, track):
    """Per-rep error against the video, plus medians across reps."""
    log, bounds, reps = result["log"], result["bounds"], result["reps"]
    # refuse if no reps or rep count differs
    if not reps:
        raise ValueError("no reps to compare")
    expected = result["expected_reps"]
    if expected is not None and len(bounds) != expected:
        raise ValueError(f"not scored: found {len(bounds)} reps, filename says {expected}")

    # sync gives t_imu matching the video up to imu time
    fit = sync(result, track)
    # drop frames with a missing position or time
    ok = np.isfinite(track["x"]) & np.isfinite(track["height"]) & np.isfinite(fit["t_imu"])
    t_vid, fore_aft, height = fit["t_imu"][ok], track["x"][ok], track["height"][ok]

    axis = result.get("axis", principal_axis(reps)[0])
    raw = result["bar_position"]
    t = log["t"]

    # A rep may run past the video by up to one frame; the video's first or last frame stands in for it there.
    # Deadlift reps end at the landing, and the tracks end within milliseconds of the last one.
    frame = float(np.median(np.diff(t_vid)))
    windows = []
    for k, (a, b) in enumerate(bounds):
        tt = t[a:b]
        # if rep is not covered do not compare rep
        if tt[0] < t_vid[0] - frame or tt[-1] > t_vid[-1] + frame:
            windows.append(None)
            continue
        # video's position exactly at each imu time
        vid = np.column_stack([np.interp(tt, t_vid, fore_aft), np.interp(tt, t_vid, height)])
        vid = vid - vid[0]
        rec = raw[a:b] - raw[a]
        # project x,y into fore-aft azis
        rec = np.column_stack([rec[:, :2] @ axis, rec[:, 2]])
        pipe = np.column_stack([reps[k][:, :2] @ axis, reps[k][:, 2]])
        pipe = pipe - pipe[0]
        agree = float(np.dot(pipe[:, 0] - pipe[:, 0].mean(), vid[:, 0] - vid[:, 0].mean()))
        windows.append({"k": k, "tt": tt, "vid": vid, "rec": rec, "pipe": pipe, "agree": agree})

    live = [w for w in windows if w is not None]
    if not live:
        raise ValueError("no rep falls inside the video")

    # The fore-aft sign is taken from the video: flip if most of the set disagrees.
    flip = sum(w["agree"] for w in live) < 0
    disagreeing = sum((w["agree"] < 0) != flip for w in live)

    def rms(a, b):
        return float(np.sqrt(((a - b) ** 2).mean()) * 100)

    def shape_rms(a, b):
        # Slide one curve so it overlaps the other best (their averages match), then measure: shape only.
        return rms(a - a.mean(), b - b.mean())

    per_rep = []
    for k, w in enumerate(windows):
        if w is None:
            per_rep.append({"rep": k, "covered": False})
            continue
        rec, pipe, vid = w["rec"], w["pipe"], w["vid"]
        if flip:
            rec = rec * [-1, 1]
            pipe = pipe * [-1, 1]
        closed_vid = detrend_rep(vid, 0, len(vid), w["tt"])
        per_rep.append({
            "rep": k,
            "covered": True,
            "raw_h_rms": rms(rec[:, 0], vid[:, 0]),
            "pipeline_h_rms": rms(pipe[:, 0], vid[:, 0]),
            "pipeline_h_max": float(np.abs(pipe[:, 0] - vid[:, 0]).max() * 100),
            "pipeline_v_rms": rms(pipe[:, 1], vid[:, 1]),
            "pipeline_v_max": float(np.abs(pipe[:, 1] - vid[:, 1]).max() * 100),
            "shape_h_rms": shape_rms(pipe[:, 0], vid[:, 0]),
            "shape_v_rms": shape_rms(pipe[:, 1], vid[:, 1]),
            "closed_h_rms": rms(pipe[:, 0], closed_vid[:, 0]),
            "null_h_rms": float(np.sqrt((vid[:, 0] ** 2).mean()) * 100),
            "video_rom_cm": float((vid[:, 1].max() - vid[:, 1].min()) * 100),
            "video_fore_aft_cm": float((vid[:, 0].max() - vid[:, 0].min()) * 100),
            "curve_video": vid,
            "curve_pipeline": pipe,
        })

    good = [r for r in per_rep if r["covered"]]

    def med(key):
        return float(np.median([r[key] for r in good]))

    side = track.get("camera_side")
    # With the camera on the right the video should need no flip; on the left it should. All lifts, bench included:
    # all 9 bench sets with video pass.
    if side not in ("left", "right"):
        sign_agrees = None
    else:
        sign_agrees = (not flip) == (side == "right")

    out = {key: med(key) for key in ("raw_h_rms", "pipeline_h_rms", "pipeline_h_max", "pipeline_v_rms",
                                     "pipeline_v_max", "shape_h_rms", "shape_v_rms", "closed_h_rms", "null_h_rms",
                                     "video_rom_cm", "video_fore_aft_cm")}
    out.update({
        "n_reps": len(bounds),
        "n_compared": len(good),
        "sync_method": fit["method"],
        "sync_offset": float(fit["offset"]),
        "sync_rms_ms": fit["rms_ms"],
        "sync_unchecked": fit.get("unchecked"),  # why the bottoms check couldn't run; None if it did, or deadlift
        "axis_flipped": bool(flip),
        "reps_disagreeing_on_sign": int(disagreeing),
        "sign_agrees_with_geometry": sign_agrees,
        "camera_side": side,
        "beats_null": out["null_h_rms"] / out["pipeline_h_rms"],
        "video_top_residual_cm": top_residual_cm(track),
        "video_rom_warnings": lifts.rom_warnings(result["lift"], [r["video_rom_cm"] / 100 for r in good]),
        "per_rep": per_rep,
    })
    return out


def dispersion(reps, n=100):
    """How far reps sit from their own average path, in cm. Blind to error that repeats every rep."""
    stack = np.stack([np.column_stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r[:, k])
                                       for k in range(3)]) for r in reps])
    dev = stack - stack.mean(axis=0)
    return {
        "horizontal_rms": float(np.sqrt((np.linalg.norm(dev[:, :, :2], axis=2) ** 2).mean()) * 100),
        "vertical_rms": float(np.sqrt((dev[:, :, 2] ** 2).mean()) * 100),
    }
