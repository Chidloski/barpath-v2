"""Find the circle of 8 stickers in one frame's detections.

Each detection votes for every centre a sticker-circle radius away from it (a
Hough transform). Peaks are refined by least squares, then kept only if the
stickers on them sit at the 45-degree spacing of the real pattern.
"""

import numpy as np

REF_R_PX = 86.6                              # a typical sticker-circle radius at 640 px high
RING_TOL = 3.0 / REF_R_PX                    # how far off the circle a sticker may sit, per pixel of radius
R_MIN, R_MAX = 45.0 / 640.0, 145.0 / 640.0   # plausible radius, as a fraction of frame height
SLOT = np.pi / 4                             # stickers every 45 degrees


def radius_bounds(shape):
    """Scales R_MIN and R_MAX into pixels for this frame height"""
    h = float(shape[0])
    return R_MIN * h, R_MAX * h


def ring_offsets(radii, step=1.0):
    """Pixel offsets around a circle of each radius."""
    out = []
    for r in radii:
        n = max(8, int(2 * np.pi * r / step))
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        out.append((np.round(r * np.sin(a)).astype(np.int32), np.round(r * np.cos(a)).astype(np.int32)))
    return out


# each point puts votes in 2x2px bins where each bin is (radius, y, x)
# each vote states this bin could be a centre for a bright spot with radius r
def vote_centres(pts, shape, rings, bin_px=2):
    H, W = shape
    hb, wb = int(np.ceil(H / bin_px)), int(np.ceil(W / bin_px))
    acc = np.zeros((len(rings), hb, wb), np.int16)
    py = np.round(pts[:, 0]).astype(np.int32)
    px = np.round(pts[:, 1]).astype(np.int32)
    for k, (dy, dx) in enumerate(rings):
        # add the ring y offset to each point's y position, divide by bin width to get this in bin rows
        # ravel then flattens this into one long list with P x M entries
        yy = ((py[:, None] + dy[None, :]) // bin_px).ravel()
        # same for x coordinates
        xx = ((px[:, None] + dx[None, :]) // bin_px).ravel()
        ok = (yy >= 0) & (yy < hb) & (xx >= 0) & (xx < wb)
        # adds 1 to each bin for every (yy, xx pair), counting duplicates
        np.add.at(acc[k], (yy[ok], xx[ok]), 1)
    return acc # return bins


def refine(pts, cy, cx, r, iters=3):
    """Least-squares circle through the points near (cy, cx, r), refitted 3 times."""
    # repeat fitting iters times, as after fitting cx, cy, r, the inliers may change
    for _ in range(iters):
        # which points are on the circle, counts if distance to radius isn't off by more than 3.5% of radius
        inliers = np.abs(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx) - r) < RING_TOL * r
        if inliers.sum() < 3:
            return cy, cx, r, inliers
        p = pts[inliers]
        # fit a circle through the inliers
        # (y-cy)^2 + (x-cx)^2 = r^2 is linear in cy, cx and r^2 - cy^2 - cx^2.
        A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
        sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
        cy, cx = sol[0], sol[1]
        r = np.sqrt(max(1e-6, sol[2] + cy ** 2 + cx ** 2))
    inliers = np.abs(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx) - r) < RING_TOL * r
    return cy, cx, r, inliers


def largest_gap_deg(pts, cy, cx):
    """Largest angular gap between points around the centre."""
    if len(pts) < 3:
        return 360.0
    a = np.sort(np.arctan2(pts[:, 0] - cy, pts[:, 1] - cx))
    return float(np.degrees(np.diff(np.concatenate([a, a[:1] + 2 * np.pi])).max()))


def lattice_fit(pts, cy, cx, tol_deg=13.0):
    """Fit the 45-degree pattern: (slots filled, rotation, rms angle error in degrees, fits mask)."""
    if len(pts) < 3:
        return 0, 0.0, 180.0, np.zeros(len(pts), bool)
    # each points angle from the centre, measured from the right
    a = np.arctan2(pts[:, 0] - cy, pts[:, 1] - cx)
    # The pattern (8 spokes) repeats every 45deg so multiplying every angle by 8 makes all the slots coincide
    phase = np.angle(np.mean(np.exp(8j * a))) / 8.0
    # get each point's nearest slot
    slot = np.round((a - phase) / SLOT).astype(int)
    resid = np.degrees(np.abs((a - phase) - slot * SLOT))
    fits = resid < tol_deg
    if not fits.any():
        return 0, phase, 180.0, fits
    rms = float(np.sqrt(np.mean(resid[fits] ** 2)))
    # returns the number of slots which fit, the phase, residual error, and the mask of which points fit
    return len(np.unique(slot[fits] % 8)), float(phase), rms, fits


def frame_hypotheses(pts, shape, radii, rings, top=6, min_inliers=5, max_gap=170.0, scan=400,
                     min_slots=4, bin_px=2):
    """Sticker circles in one frame, best first, as dicts of cy, cx, r, nslot, phase, merit."""
    if len(pts) < min_inliers:
        return []
    # vote then flatten the bins
    acc = vote_centres(pts, shape, rings, bin_px)
    flat = acc.ravel()
    r_lo, r_hi = radius_bounds(shape)
    n = min(scan, flat.size)
    # pick the scan busiest bins with busiest first
    idx = np.argpartition(-flat, n - 1)[:n]
    idx = idx[np.argsort(-flat[idx])]

    out, seen = [], []
    for i in idx:
        # stop once a bin has fewer than min_inliers votes, after this everything after is even quieter
        if flat[i] < min_inliers:
            break
        # turn index back into (radius, row, column)
        k, yb, xb = np.unravel_index(i, acc.shape)
        # refine a circle
        cy, cx, r, inliers = refine(pts, (yb + 0.5) * bin_px, (xb + 0.5) * bin_px, radii[k])
        # reject if fewer than min_outliers or radius outside the bounds
        if inliers.sum() < min_inliers or not (r_lo <= r <= r_hi):
            continue
        p = pts[inliers]
        # reject if largest_gap_deg > 170deg, means all points are on one side and we have fit an arc
        if largest_gap_deg(p, cy, cx) > max_gap:
            continue
        # reject if within 6px to a circle (centre and radius) that we have already seen
        if any(abs(cy - c[0]) < 6 and abs(cx - c[1]) < 6 and abs(r - c[2]) < 6 for c in seen):
            continue
        seen.append((cy, cx, r))
        nslot, phase, rms, _ = lattice_fit(p, cy, cx)
        # reject if the lattice_fit fits fewer than min_slots
        if nslot < min_slots:
            continue
        # append survivors
        out.append(dict(cy=cy, cx=cx, r=r, nslot=nslot, phase=phase, merit=nslot - rms / 90.0))
    # output the survivor with the best merit (slots - rms/90)
    out.sort(key=lambda h: -h["merit"])
    return out[:top]
