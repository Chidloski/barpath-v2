"""Pick candidate sticker circles to track, and score the resulting tracks."""

import numpy as np

from . import circles
from .detect import strict_points

TIE_WINDOW = 0.80  # tracks scoring within this fraction of the best count as a tie


def sample_frames(n_frames, n=48):
    return np.unique(np.linspace(0, n_frames - 1, min(n, n_frames)).astype(int))


def candidates(dets, shape, n_sample=48, r_tol=7.0, keep=8, min_slots=4):
    """Circle sizes that recur across 48 sample frames, most evidence first.

    Each candidate has a radius, the frames it was seen in, and the best
    hypothesis in each of those frames (the start points for tracking).
    """
    radii = np.arange(*circles.radius_bounds(shape), 1.5)
    rings = circles.ring_offsets(radii)
    pool = []
    # run frame_hypothesis on each sample frame, take the top 8 and pool each circle with its frame number
    for i in sample_frames(len(dets), n_sample):
        for h in circles.frame_hypotheses(strict_points(dets[i]), shape, radii, rings, top=8, scan=800,
                                          min_inliers=4, min_slots=min_slots):
            h["frame"] = int(i)
            pool.append(h)

    out = []
    for r0 in np.arange(*circles.radius_bounds(shape), 2.0):
        best = {}
        for h in pool:
            # for every radius in the bounds, in 2px steps, collect circles within r_tol px and keep only the best frame by merit
            if abs(h["r"] - r0) <= r_tol and (h["frame"] not in best or h["merit"] > best[h["frame"]]["merit"]):
                best[h["frame"]] = h
        if len(best) < 3:
            continue
        frames = sorted(best)
        slots = np.array([best[f]["nslot"] for f in frames])
        # record the mean radius, the frames it was seen in (best circle in each), and its evidence
        out.append(dict(r=float(np.median([best[f]["r"] for f in frames])), frames=frames, best=best,
                        evidence=float(np.clip(slots - (min_slots - 1), 0, None).sum())))
    out.sort(key=lambda c: -c["evidence"]) # sort by evidence

    # keep up to the best 8 groups at least 8px aprt in radius
    kept = []
    for c in out:
        if all(abs(c["r"] - k["r"]) > 8 for k in kept):
            kept.append(c)
        if len(kept) >= keep:
            break
    return kept


def rom_plausibility(travel_m, rom_lo, rom_hi, hi_slack=1.5):
    """1 for a believable vertical travel, falling off with the square of how far outside it is."""
    p = 1.0 if travel_m >= rom_lo else max(1e-3, (travel_m / rom_lo) ** 2)
    if travel_m > hi_slack * rom_hi:
        p *= max(1e-3, (hi_slack * rom_hi / travel_m) ** 2)
    return float(p)


def score_track(trk, m_per_px, rom):
    """Coverage x stickers per frame, discounted for jitter, fit error and implausible travel."""
    ok = [t for t in trk if t is not None]
    if len(ok) < 5:
        return 0.0
    coverage = len(ok) / len(trk) # percentage of frames tracked
    slots = float(np.median([len(t["slots"]) for t in ok])) # median stickers in tracked frames
    cy = np.array([t["cy"] for t in ok])
    cx = np.array([t["cx"] for t in ok])
    frame = np.array([t["frame"] for t in ok])
    jitter = float(np.median(np.hypot(np.diff(cy), np.diff(cx)) / np.maximum(np.diff(frame), 1))) # median centre movement per frame
    rms = float(np.median([t["rms"] for t in ok])) # median rms error
    lo, hi = np.percentile(cy, [1, 99])
    plaus = rom_plausibility(float((hi - lo) * m_per_px), *rom) # is vertical travel believable for this lift
    return float(coverage * slots * np.exp(-jitter / 8.0) * np.exp(-rms / 6.0) * plaus)


def ring_blob(dets, cand, tol=3.0, max_dets=80):
    """Median sticker contrast of the detections on this candidate's circle."""
    vals = []
    for f in cand["frames"]:
        # strict detections in frame f
        d = np.asarray(dets[f], float)
        d = d[d[:, 5] == 0][:max_dets]
        if len(d) == 0:
            continue
        h = cand["best"][f] # candidate's circle in frame
        # distance away from the circumference must be less than 3px
        on = np.abs(np.hypot(d[:, 0] - h["cy"], d[:, 1] - h["cx"]) - h["r"]) < tol
        if on.sum() >= 3:
            vals.append(np.median(d[on, 2]))
    # return the median contrast for the stickers
    return float(np.median(vals)) if vals else 0.0


def prefer_sticker_ring(scored):
    """Sort (score, blob, ...) tuples by score, but among near-ties put the most sticker-like circle first.

    Other round things (bolt holes, the plate rim) can track nearly as well as
    the stickers; the stickers have the highest contrast.
    """
    scored = sorted(scored, key=lambda s: -s[0])
    if len(scored) < 2 or scored[0][0] <= 0:
        return scored
    top = scored[0][0]
    near = sorted([s for s in scored if s[0] >= TIE_WINDOW * top], key=lambda s: -s[1])
    return near + [s for s in scored if s[0] < TIE_WINDOW * top]
