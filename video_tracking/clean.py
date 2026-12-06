"""Reject bad frames from a raw track, bridge short gaps and smooth."""

import warnings

import numpy as np
from scipy.signal import savgol_filter

V_MAX_MS = 5.0         # moving faster than this between frames is a tracking jump
MAX_RESID_CM = 2.0     # a circle fit worse than this is a bad frame
MAX_GAP_S = 0.20       # gaps up to this long are bridged with a straight line
SMOOTH_S = 0.167       # Savitzky-Golay window
SMOOTH_ORDER = 2
CONDEMN_FRAC = 0.02    # if more frames than this jump, the whole track is broken
GLITCH_CM = 15.0       # a short run of frames this far off the path either side of it is a glitch
GLITCH_SIDE = 4        # good frames each side of the run that must lie on one parabola
GLITCH_FIT_CM = 1.0    # how closely they must (rms)


def off_path(t, x, h, run, side):
    """Whether the side frames lie on one parabola in time and every frame in run is more than GLITCH_CM off it."""
    t0 = t[run].mean()  # centre the times so the fit is well conditioned

    def basis(f):
        return np.column_stack([np.ones(len(f)), t[f] - t0, (t[f] - t0) ** 2])

    pos_side, pos_run = np.column_stack([x[side], h[side]]), np.column_stack([x[run], h[run]])
    coef = np.linalg.lstsq(basis(side), pos_side, rcond=None)[0]
    fit_cm = np.sqrt(((pos_side - basis(side) @ coef) ** 2).sum(axis=1).mean()) * 100
    off_cm = np.hypot(*(pos_run - basis(run) @ coef).T) * 100
    return fit_cm < GLITCH_FIT_CM and off_cm.min() > GLITCH_CM


def glitch_at(t, x, h, good, j):
    """Length of the shortest glitch starting at frame good[j], or 0 if there is none."""
    n = 1
    # the good frames either side must be close enough for bridging to fill the run
    while j + n + GLITCH_SIDE <= len(good) and t[good[j + n]] - t[good[j - 1]] <= MAX_GAP_S:
        side = np.r_[good[j - GLITCH_SIDE:j], good[j + n:j + n + GLITCH_SIDE]]
        if off_path(t, x, h, good[j:j + n], side):
            return n
        n += 1
    return 0


def glitches(t, x, h, bad):
    """Runs of frames that leave a smooth path and come back to it: the tracker briefly on another object.

    The jump rule only catches a one-frame spike. On a longer glitch it blames the first bad frame and the first
    good one after it, so the bad frames between are kept and bridging spreads them. A run counts here if
    bridging can fill it (the good frames either side are no more than MAX_GAP_S apart), the GLITCH_SIDE good
    frames each side lie on one parabola, and every frame in the run is more than GLITCH_CM off it. Deadlift
    landings are real corners and sit up to about 12 cm off such a parabola, so GLITCH_CM stays above that;
    the glitches in the saved tracks are 19-44 cm off.
    """
    found = np.zeros(len(t), bool)
    while True:  # once a glitch is out, one next to it can show
        good = np.nonzero(~(bad | found))[0]
        new = np.zeros(len(t), bool)
        j = GLITCH_SIDE
        while j < len(good) - GLITCH_SIDE:
            n = glitch_at(t, x, h, good, j)
            new[good[j:j + n]] = True
            j += max(n, 1)
        if not new.any():
            return found
        found |= new


def bad_frames(t, x, h, resid_cm):
    """Masks of bad frames (missing, jumping, poorly fitted or in a short glitch) and of the jumps alone."""
    missing = ~(np.isfinite(x) & np.isfinite(h)) # tracker has no fit
    jump = np.zeros(len(t), bool)
    fin = np.nonzero(~missing)[0]
    if fin.size >= 2:
        dt = np.diff(t[fin])
        dt[dt <= 0] = np.nan
        # check the speed between consecutive good frames is over 5m/s
        over = (np.abs(np.diff(x[fin])) / dt > V_MAX_MS) | (np.abs(np.diff(h[fin])) / dt > V_MAX_MS)
        edges = np.nonzero(over)[0]
        jump[fin[edges + 1]] = True  # blame the frame after a jump
        for e in edges:
            if e > 0 and over[e - 1]:  # a jump out and straight back: blame the frame in between
                jump[fin[e]] = True
                jump[fin[e + 1]] = False
    poor = resid_cm > MAX_RESID_CM
    glitch = glitches(t, x, h, missing | jump | poor)
    return missing | jump | poor | glitch, jump


def bridge(t, y, bad):
    """Blank the bad frames, then fill gaps shorter than MAX_GAP_S by interpolation."""
    y = y.copy()
    y[bad] = np.nan
    holes = np.nonzero(~np.isfinite(y))[0]
    if np.isfinite(y).sum() < 2 or holes.size == 0:
        return y
    for run in np.split(holes, np.nonzero(np.diff(holes) != 1)[0] + 1):
        lo, hi = run[0] - 1, run[-1] + 1
        if lo < 0 or hi >= len(y) or t[hi] - t[lo] > MAX_GAP_S:
            continue
        y[run] = np.interp(t[run], [t[lo], t[hi]], [y[lo], y[hi]])
    return y


def smooth(t, y):
    """Savitzky-Golay smoothing over each unbroken run of frames."""
    y = y.copy()
    w = max(SMOOTH_ORDER + 1, int(round(SMOOTH_S / np.median(np.diff(t)))))
    if w % 2 == 0:
        w += 1
    idx = np.nonzero(np.isfinite(y))[0]
    for run in np.split(idx, np.nonzero(np.diff(idx) != 1)[0] + 1):
        if len(run) <= SMOOTH_ORDER + 1:
            continue
        ww = min(w, len(run) if len(run) % 2 else len(run) - 1)
        if ww <= SMOOTH_ORDER:
            continue
        y[run] = savgol_filter(y[run], ww, SMOOTH_ORDER)
    return y


def clean(path, name=""):
    """Return a copy of the track with x and height cleaned; the raw ones kept as x_raw, height_raw."""
    t, x, h = path["t"], path["x"], path["height"]
    bad, jump = bad_frames(t, x, h, path["residual_px"] * path["m_per_px_t"] * 100.0) # convert fit error to cm and run bad_Frames
    out = dict(path, x_raw=x.copy(), height_raw=h.copy(), rejected=bad, n_rejected=int(bad.sum()),
               condemned=bool(jump.mean() > CONDEMN_FRAC))

    if out["condemned"]:
        warnings.warn(f"{name}: {100 * jump.mean():.1f}% of frames jump faster than free fall; "
                      "the track is broken, so it is left uncleaned")
        out["conditioned"] = False
        return out

    out["x"] = smooth(t, bridge(t, x, bad))
    out["height"] = smooth(t, bridge(t, h, bad))
    out["conditioned"] = True
    fin = np.isfinite(out["height"])
    if fin.sum() > 2:
        lo, hi = np.nanpercentile(out["height"][fin], [1, 99])
        out["travel_m"] = float(hi - lo)
    return out
