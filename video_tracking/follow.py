"""Follow one candidate sticker circle through the clip, frame by frame.

From a few well-separated start frames, track forwards and backwards. Each frame
predicts the centre from a damped velocity, takes the detections near the
predicted circle and refits it. After a few misses, search the whole frame for
a circle of the same size near where it was lost.
"""

import numpy as np

from . import circles
from .detect import all_points, strict_points

MAX_STEP = 75.0 / circles.REF_R_PX            # largest centre jump per frame, per pixel of radius
DIAMETER_TOL = 0.10                           # refitted radius must stay within 10% of the locked one
LATTICE_AGREE = 8.0 / circles.REF_R_PX        # how well the per-sticker centre estimates must agree
MAX_MISSES = 25

REACQ_AFTER = 3        # misses before searching the whole frame
REACQ_STRIDE = 3       # then search every 3rd frame
REACQ_R_TOL = 0.12     # the found circle's radius must be within 12% of the locked one
REACQ_MIN_SLOTS = 6
REACQ_VERIFY_N = 6     # a find must then track for 4 of the next 6 frames
REACQ_VERIFY_OK = 4
REACQ_BASE_REACH = 25.0 / circles.REF_R_PX
REACQ_SPEED_SLACK = 12.0 / circles.REF_R_PX
REACQ_MAX_REACH = 450.0 / circles.REF_R_PX


def fit_ellipse(p):
    """Centre and semi-axes of the conic through the points, or None if it isn't an ellipse.

    The camera sees the plate's circle at an angle, so it appears as an ellipse.
    """
    y, x = p[:, 0], p[:, 1]
    my, mx = y.mean(), x.mean()
    s = max(1e-6, np.sqrt(((y - my) ** 2 + (x - mx) ** 2).mean()))
    Y, X = (y - my) / s, (x - mx) / s
    # give the coefficients for the unknowns as a matrix
    D = np.column_stack([X ** 2, X * Y, Y ** 2, X, Y, np.ones(len(p))])
    # solve for unknowns
    a, b, c, d, e, f = np.linalg.svd(D, full_matrices=False)[2][-1]
    # check it is an ellipse
    disc = b ** 2 - 4 * a * c
    if disc >= 0:
        return None
    # centre can be found from 2aX + bY + d = 0 and bX + 2cY + e = 0
    x0 = (2 * c * d - b * e) / disc
    y0 = (2 * a * e - b * d) / disc
    num = 2 * (a * e ** 2 + c * d ** 2 + f * b ** 2 - b * d * e - 4 * a * c * f)
    root = np.sqrt(max(1e-12, (a - c) ** 2 + b ** 2))
    t1, t2 = num * ((a + c) + root), num * ((a + c) - root)
    if t1 <= 0 or t2 <= 0:
        return None
    # axes must be positive
    ax1, ax2 = -np.sqrt(t1) / disc, -np.sqrt(t2) / disc
    if ax1 <= 0 or ax2 <= 0:
        return None
    # scale and shift back to pixels
    return y0 * s + my, x0 * s + mx, max(ax1, ax2) * s, min(ax1, ax2) * s


def lattice_centre(p, slots, phase, r):
    """Centre implied by each sticker's slot at radius r: their median, if they agree."""
    th = phase + slots * (np.pi / 4) # each stickers angle around the plate
    # step back one radius to get the centre
    ey = p[:, 0] - r * np.sin(th)
    ex = p[:, 1] - r * np.cos(th)
    # get median of these centres
    cy, cx = float(np.median(ey)), float(np.median(ex))
    # reject if they don't agree
    if float(np.median(np.hypot(ey - cy, ex - cx))) > LATTICE_AGREE * r:
        return None
    return cy, cx


def step(pts, cy, cx, r, phase, tol, r_lock, slot_tol=13.0):
    """Refit the circle near (cy, cx) in one frame, or None.

    Needs 5 of the 8 slots filled. Fits an ellipse if the stickers go far
    enough round the circle; otherwise uses the slot pattern at the locked radius.
    """
    # detections near the predicted ring
    p = pts[np.abs(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx) - r) < tol]
    if len(p) < 3:
        return None

    # match each spot to its nearest slot using the phase
    a = np.arctan2(p[:, 0] - cy, p[:, 1] - cx)
    k = np.round((a - phase) / circles.SLOT)
    resid = (a - phase) - k * circles.SLOT
    fits = np.abs(np.degrees(resid)) < slot_tol
    if fits.sum() < 3:
        return None
    p, k, resid = p[fits], k[fits], resid[fits]
    _, first = np.unique(k % 8, return_index=True)  # one sticker per slot
    p, k, resid = p[first], k[first], resid[first]
    slots = (k % 8).astype(int)
    phase = phase + float(np.mean(resid)) # nudge the phase by the average angle error
    if len(p) < 5:
        return None

    # if the stickers spread round the circle (no gap larger than 100deg) fit an ellipse
    # -> radius being the average of its two semi-axes
    ellipse = fit_ellipse(p) if circles.largest_gap_deg(p, cy, cx) <= 100.0 else None
    if ellipse is not None:
        ncy, ncx, major, minor = ellipse
        nr = 0.5 * (major + minor)
    else:
        centre = lattice_centre(p, slots, phase, r_lock)
        if centre is None:
            return None
        (ncy, ncx), nr = centre, r_lock

    # check the radius within 10% of the locked one, and centre within MAX_STEP of prediction
    if abs(nr - r_lock) > DIAMETER_TOL * r_lock:
        return None
    if np.hypot(ncy - cy, ncx - cx) > MAX_STEP * nr:
        return None
    d = np.hypot(p[:, 0] - ncy, p[:, 1] - ncx)
    return dict(cy=ncy, cx=ncx, r=nr, phase=phase, slots=np.sort(slots),
                rms=float(np.sqrt(np.mean((d - nr) ** 2))))


def first_step(point_sets, cy, cx, r, phase, tol, r_lock):
    """Try strict then relaxed detections, each at three widening tolerances."""
    for pts in point_sets:
        for t in (tol, tol * 1.8, tol * 3.0):
            st = step(pts, cy, cx, r, phase, t, r_lock)
            if st is not None:
                return st
    return None


def reacquire(pts, shape, r_lock, radii, rings, last_cy, last_cx, gap, speed):
    """A circle of the locked size within reach of where it was lost, or None."""
    reach = min(REACQ_MAX_REACH * r_lock, gap * (speed + REACQ_SPEED_SLACK * r_lock) + REACQ_BASE_REACH * r_lock)
    for h in circles.frame_hypotheses(pts, shape, radii, rings, top=4, min_inliers=4, min_slots=REACQ_MIN_SLOTS):
        if abs(h["r"] - r_lock) / r_lock <= REACQ_R_TOL and np.hypot(h["cy"] - last_cy, h["cx"] - last_cx) <= reach:
            return h
    return None


def holds(dets, f0, direction, h, r_lock, tol):
    """Does tracking from h at frame f0 succeed in 4 of the next 6 frames?"""
    cy, cx, r, phase = h["cy"], h["cx"], h["r"], h["phase"]
    n_ok = 0
    for j in range(1, REACQ_VERIFY_N + 1):
        f = f0 + direction * j
        if not 0 <= f < len(dets):
            break
        st = step(strict_points(dets[f]), cy, cx, r, phase, tol * 1.8, r_lock)
        if st is None:
            continue
        n_ok += 1
        cy, cx, phase = st["cy"], st["cx"], st["phase"]
    return n_ok >= REACQ_VERIFY_OK


def start_ok(dets, f0, h, r_lock, tol):
    """A start frame is good if tracking holds in either direction (or there's no room to check)."""
    tried = False
    for direction in (1, -1):
        if 0 <= f0 + direction * REACQ_VERIFY_N < len(dets):
            tried = True
            if holds(dets, f0, direction, h, r_lock, tol):
                return True
    return not tried


def track_clip(dets, shape, cand, n_starts, tol=6.0, damp=0.6):
    """Per-frame fits (dicts, or None where lost) for one candidate circle."""
    n = len(dets)
    out = [None] * n
    r_lock = cand["r"]

    # Start from the best-fitting sample frames, spread through the clip.
    ranked = sorted(cand["frames"], key=lambda f: -cand["best"][f]["merit"])
    starts = []
    for f in ranked:
        # keep a start only if they are n / (n_start + 1) frames apart
        if all(abs(f - g) > n / (n_starts + 1) for g in starts):
            starts.append(f)
        if len(starts) >= n_starts:
            break
    if len(starts) > 1:
        # check each with start_ok
        starts = [f for f in starts if start_ok(dets, f, cand["best"][f], r_lock, tol)] or starts

    radii = np.arange(r_lock * (1 - REACQ_R_TOL), r_lock * (1 + REACQ_R_TOL), 1.5)
    rings = circles.ring_offsets(radii)
    for f in starts:
        track_from(dets, cand["best"][f], f, r_lock, out, tol, damp, shape, radii, rings)
    return out


def track_from(dets, h, f0, r_lock, out, tol, damp, shape, radii, rings):
    """Track forwards then backwards from frame f0. Where a frame already has a fit
    (from another start), keep whichever has more stickers."""
    for direction in (1, -1):
        cy, cx, r, phase = h["cy"], h["cx"], h["r"], h["phase"]
        vy = vx = 0.0
        f, misses, lost_speed = f0, 0, 0.0
        while 0 <= f < len(dets):
            pts = strict_points(dets[f])
            # predicted centre = last_centre + velocity
            pcy, pcx = cy + vy * direction, cx + vx * direction
            # try and find near the prediction
            st = first_step((pts, all_points(dets[f])), pcy, pcx, r, phase, tol, r_lock)

            # if prediction misses REACQ_AFTER times, then we reacquire
            if st is None and misses + 1 >= REACQ_AFTER and (misses + 1 - REACQ_AFTER) % REACQ_STRIDE == 0:
                got = reacquire(pts, shape, r_lock, radii, rings, cy, cx, misses + 1, lost_speed)
                if got is not None:
                    cand = step(pts, got["cy"], got["cx"], got["r"], got["phase"], tol * 1.8, r_lock)
                    # if it finds a circle of the right size within reach, jump there and reset velocity
                    if cand is not None and holds(dets, f, direction, got, r_lock, tol):
                        cy, cx, r, phase = got["cy"], got["cx"], got["r"], got["phase"]
                        vy = vx = 0.0
                        st = cand

            # if that missed
            if st is None:
                # count the miss
                if misses == 0:
                    lost_speed = float(np.hypot(vy, vx))
                misses += 1
                # give up after a certain amount in a row
                if misses > MAX_MISSES:
                    break
                # move to predicted centre and shrink the velocity by damp each frame
                cy, cx = pcy, pcx
                vy *= damp
                vx *= damp
            # if found
            else:
                misses = 0 # reset misses
                new_vy = (st["cy"] - cy) * direction
                new_vx = (st["cx"] - cx) * direction
                # 60% old velocity + 40% new velocity (smoothing)
                vy = damp * vy + (1 - damp) * new_vy
                vx = damp * vx + (1 - damp) * new_vx
                cy, cx, phase = st["cy"], st["cx"], st["phase"]
                r = 0.9 * r + 0.1 * st["r"]
                # record the fit unless another start already recorded one with at least as many stickers
                if out[f] is None or len(st["slots"]) > len(out[f]["slots"]):
                    st["frame"] = f
                    out[f] = st
            f += direction
