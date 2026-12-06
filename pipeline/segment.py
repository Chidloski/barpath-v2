"""Find the floor impacts and split a set into reps.

Two routes:
- Three or more floor impacts (deadlift): each rep runs from one impact to the next.
- Otherwise: band-pass the vertical velocity, find its upward "lobes", drop those that
  move too much sideways, keep the cluster that look alike, then grow each one into a
  full down-and-up cycle.
"""

from collections import namedtuple

import numpy as np
from scipy.signal import butter, filtfilt

from .correct import detrend_set
from .load import G

# A stretch of velocity with one sign: index of its extreme, start, stop, signed area (m).
Lobe = namedtuple("Lobe", "peak start stop area")


def rolling_var(x, w):
    pad = w // 2
    xp = np.pad(x, (pad, w - 1 - pad), mode="edge")
    c1 = np.concatenate([[0.0], np.cumsum(xp)])
    c2 = np.concatenate([[0.0], np.cumsum(xp ** 2)])
    n = len(x)
    # same trick as used in stillest window
    # each index holds the window's total for the window starting at this index
    s1 = c1[w:w + n] - c1[:n]
    s2 = c2[w:w + n] - c2[:n]
    return np.maximum(s2 / w - (s1 / w) ** 2, 0.0)


def bandpass(v, fs, lo=0.12, hi=3.0):
    # designs a filter that passes 0.12-3Hz
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], "band")
    return filtfilt(b, a, v)


# ---- floor impacts ---------------------------------------------------------

def wrist_rate_before(log, k, look_s=1.0, settle_s=0.25, span_s=0.30):
    """Median wrist rotation rate in the second before the spike near sample k."""
    fs = log["fs"]
    mag = np.linalg.norm(log["accel"], axis=1)
    rate = np.linalg.norm(log["gyro"], axis=1)

    w = int(round(span_s * fs)) # get search radius in samples
    lo, hi = max(k - w, 0), min(k + w, len(mag))
    peak = int(np.argmax(mag[lo:hi])) + lo # find actual peak
    # look at a period before the peak (given by look_s and settle_s) and return median wrist rate
    lead = slice(max(peak - int(round(look_s * fs)), 0), max(peak - int(round(settle_s * fs)), 1))
    return float(np.median(rate[lead]))


def spikes(log, threshold_g=6.0, refractory_s=1.5, skip_s=5.0):
    """Samples where acceleration first goes over threshold_g, at least refractory_s apart."""
    t = log["t"]
    mag = np.linalg.norm(log["accel"], axis=1) / G
    start = int(skip_s * log["fs"])
    peaks = []
    # skip the first start seconds, have to use + start as slice renumbers from 0
    for i in np.flatnonzero(mag[start:] > threshold_g) + start:
        # keep a sample only if its the first, or 1.5 seconds after the last one
        if not peaks or t[i] - t[peaks[-1]] > refractory_s:
            peaks.append(int(i))
    return peaks


def impact_anchors(log, max_wrist_rate=1.3):
    """Samples where the bar hits the floor: a spike with a still wrist before it.
    A spike while the wrist is already rotating is a hand movement, not a landing."""
    return [k for k in spikes(log) if wrist_rate_before(log, k) < max_wrist_rate]


def dwell_instants(log, bounds, interior=0.6, window_s=0.10):
    """The steadiest sample in the middle 60% of each rep: where acceleration and rotation rate change least.

    Not the same as the bottom. On bench it is close (median 0.09 s early); on squat it is often on the way down
    (median 0.31 s early, up to 41 cm above the bottom), because the descent is smoother than the turnaround. That
    is still close enough for its one use, checking that the sync isn't a whole rep out.
    """
    w = max(int(round(window_s * log["fs"])), 3)
    av = rolling_var(np.linalg.norm(log["accel"], axis=1), w)
    gv = rolling_var(np.linalg.norm(log["gyro"], axis=1), w)
    score = av / (np.median(av) + 1e-12) + gv / (np.median(gv) + 1e-12)

    out = []
    for a, b in bounds:
        n = b - a
        if n < 3:
            continue
        margin = (1.0 - interior) / 2.0
        lo, hi = a + int(margin * n), a + int((1.0 - margin) * n)
        if hi <= lo:
            lo, hi = a, b
        out.append(int(lo + int(np.argmin(score[lo:hi]))))
    return out


# ---- rep boundaries --------------------------------------------------------

def rep_bounds(log, vertical_velocity, position, impacts, similarity=0.7, peak_ratio=2.5, min_area=0.08,
               min_upright=2.0):
    """List of (start, stop) sample indices, one per rep."""
    t = log["t"]
    # bandpass removes slow drift and fast noise from vertical velocity
    v = bandpass(vertical_velocity, log["fs"])
    # lobes are a stretch where velocity keeps the same sign
    lobes = find_lobes(v, t, min_area)
    # positions of upward lobes
    upward = [k for k, lobe in enumerate(lobes) if lobe.area > 0]
    if not upward:
        return []

    # if we have impacts, reps run from one impact to the next
    # -> This fires for deadlifts
    if len(impacts) >= 3:
        return cycles_from_impacts(t, impacts)

    # some lobes will be from walking around and racking
    # thus upright gives vertical travel / horizontal travel which helps us to pick the real lobes
    upright = {lobes[k].start: verticality(position, t, absorb(lobes, k, False, -1, len(v)))
               for k in upward}
    # remove any that have too much sideways movement (if that would be all of them, keep them all)
    upward = [k for k in upward if upright[lobes[k].start] >= min_upright] or upward
    # keep the largest group with a similar shape, speed, and rhythm
    chosen = similar_cluster(v, t, [lobes[k] for k in upward], similarity, peak_ratio, upright)
    # add back any nearly as upright as the chosen, and at least half as tall
    chosen = readmit(lobes, upward, chosen, upright)

    # If each chosen lobe has its own floor impact, a rep ends after the lift; else before it.
    sets_down = bool(impacts) and len(impacts) == len(chosen)

    # widen the lobes to include the downward lobe
    return full_cycles(lobes, chosen, sets_down, len(v))


def find_lobes(v, t, min_area):
    sign = np.sign(v)
    sign[sign == 0] = 1 # count exact zeroes as positive
    # find the start of each lobe
    edges = np.r_[0, np.flatnonzero(np.diff(sign)) + 1, len(v)]

    out = []
    # zip edges with shifted edges to get start and end of each lobe
    # check if lobe is long enough and if it has enough area
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 5:
            continue
        area = float(np.trapezoid(v[a:b], t[a:b]))
        if abs(area) < min_area:
            continue
        extreme = a + int(np.argmax(v[a:b]) if area > 0 else np.argmin(v[a:b]))
        out.append(Lobe(extreme, a, b, area))
    return out


def reps_without_impact(bounds, impacts):
    """Rep numbers (from 1) with no floor impact inside them. A deadlift rep found from lobes should end with
    the plates landing; one that doesn't is probably not the lift."""
    return [k for k, (a, b) in enumerate(bounds, start=1) if not any(a <= i < b for i in impacts)]


def cycles_from_impacts(t, impacts):
    """Each rep ends at an impact and starts at the previous one (the first gets the median gap)."""
    gaps = np.diff([t[k] for k in impacts])
    lead = float(np.median(gaps))
    bounds = []
    # go back one median from the first impact
    start = int(np.searchsorted(t, t[impacts[0]] - lead))
    for k in impacts:
        stop = min(int(k) + 1, len(t))
        if stop > start:
            bounds.append((start, stop))
        start = stop
    return bounds


def verticality(position, t, window):
    """Vertical travel over horizontal travel in a window, after a linear detrend."""
    rep = detrend_set(position, [window], t)[0]
    horizontal = float(np.hypot(np.ptp(rep[:, 0]), np.ptp(rep[:, 1])))
    return float(rep[:, 2].max() - rep[:, 2].min()) / max(horizontal, 1e-9)


def shape(v, t, i, half_s=1.5, m=120):
    """The velocity around sample i, resampled and normalised, for comparing lobes."""
    grid = np.linspace(t[i] - half_s, t[i] + half_s, m)
    w = np.interp(grid, t, v, left=0.0, right=0.0)
    w = w - w.mean()
    n = np.linalg.norm(w)
    return w / n if n > 0 else w


def grow(shapes, peaks, seed, similarity, peak_ratio):
    """Grow a cluster of lobes that look like the seed and have similar peak speed."""
    keep = (shapes @ shapes[seed]) > similarity
    for _ in range(6):
        template = np.median(shapes[keep], axis=0)
        norm = np.linalg.norm(template)
        if norm == 0:
            break
        template = template / norm
        med_peak = np.median(peaks[keep])
        new = ((shapes @ template) > similarity) & (peaks < med_peak * peak_ratio) & (peaks > med_peak / peak_ratio)
        if np.array_equal(new, keep) or not new.any():
            break
        keep = new
    return keep


def similar_cluster(v, t, lobes, similarity, peak_ratio, upright):
    """The biggest group of alike lobes, trimmed to a steady rhythm, with near-duplicates merged."""
    shapes = np.array([shape(v, t, lobe.peak) for lobe in lobes])
    peaks = np.array([np.abs(v[lobe.start:lobe.stop]).max() for lobe in lobes])
    times = np.array([t[lobe.peak] for lobe in lobes])

    best, best_score = None, None
    for seed in range(len(lobes)):
        keep = grow(shapes, peaks, seed, similarity, peak_ratio)
        if not keep.any():
            continue
        n = int(keep.sum())
        # Tie-break: later cluster if several lobes, else the most upright single lobe.
        second = float(np.median(times[keep])) if n > 1 else upright.get(lobes[int(np.argmax(keep))].start, 0.0)
        if best_score is None or (n, second) > best_score:
            best, best_score = keep, (n, second)

    if best is None:
        return []
    chosen = steadiest_run([lobe for lobe, k in zip(lobes, best) if k], t)

    if len(chosen) > 2:
        span = np.median(np.diff([t[lobe.peak] for lobe in chosen]))
        merged = [chosen[0]]
        for lobe in chosen[1:]:
            if t[lobe.peak] - t[merged[-1].peak] < 0.6 * span:
                if lobe.area > merged[-1].area:
                    merged[-1] = lobe
            else:
                merged.append(lobe)
        chosen = merged
    return chosen


def gap_drift(gaps):
    """Largest ratio between consecutive gaps (1 = perfectly steady)."""
    if len(gaps) < 2:
        return 1.0
    return float(np.maximum(gaps[1:] / gaps[:-1], gaps[:-1] / gaps[1:]).max())


def steadiest_run(chosen, t, tol=1.50):
    """The longest run of lobes whose spacing stays steady."""
    if len(chosen) < 3:
        return chosen

    times = [t[lobe.peak] for lobe in chosen]
    runs = []
    for i in range(len(chosen)):
        j = i + 1
        while j < len(chosen):
            gaps = np.diff(times[i:j + 1])
            if gaps.min() <= 0 or gap_drift(gaps) > tol:
                break
            j += 1
        runs.append((j - i, -gap_drift(np.diff(times[i:j])), float(np.median(times[i:j])), i, j))

    best = max(runs, key=lambda r: (r[0], r[1], r[2]))
    return chosen[best[3]:best[4]]


def readmit(lobes, upward, chosen, upright, min_cluster=2, slack=0.7, min_size=0.5):
    """Add back upward lobes at least slack times as upright as the least upright chosen one, and that go up at
    least min_size times as far as the median chosen one (real reps in a set are within about 15% of it)."""
    # if we have less than min_cluster lobes, we don't have enough information to confidently add other lobes
    if len(chosen) < min_cluster:
        return chosen
    starts = {lobe.start for lobe in chosen}
    bar = slack * min(upright[lobe.start] for lobe in chosen)
    height = min_size * np.median([lobe.area for lobe in chosen])  # a lobe's area is how far it goes up, in metres
    extra = [lobes[k] for k in upward
             if lobes[k].start not in starts and upright[lobes[k].start] >= bar and lobes[k].area >= height]
    if not extra:
        return chosen
    return sorted(chosen + extra, key=lambda lobe: lobe.start)


def absorb(lobes, k, sets_down, before, after, balance=0.5):
    """Widen upward lobe k to a full rep by taking in neighbours until enough downward
    area (balance x its own area) is gathered. Grows forwards if the bar is set down
    after each rep, else backwards. Stops at the neighbouring reps' peaks."""
    start, stop = lobes[k].start, lobes[k].stop
    gathered = 0.0
    # sets the direction, squat and bench need to look for a negative lobe before the positive lobe
    step = 1 if sets_down else -1
    j = k

    # gather lobes until we recover at least half of the range of motion
    while gathered < balance * abs(lobes[k].area):
        j += step
        if j < 0 or j >= len(lobes):
            break
        if sets_down and lobes[j].peak >= after:
            break
        if not sets_down and lobes[j].peak <= before:
            break
        if sets_down:
            stop = lobes[j].stop
        else:
            start = lobes[j].start
        if lobes[j].area < 0:
            gathered += abs(lobes[j].area)
    return start, stop


def full_cycles(lobes, chosen, sets_down, n):
    """Adds the downward lobes corresponding to the upwards lobes"""
    index = {lobe.start: k for k, lobe in enumerate(lobes)}
    limits = [lobe.peak for lobe in chosen]

    # use absorb to find the downwards portion of the rep, seeding with out lobe
    out = []
    for i, lobe in enumerate(chosen):
        before = limits[i - 1] if i > 0 else -1
        after = limits[i + 1] if i + 1 < len(limits) else n
        out.append(absorb(lobes, index[lobe.start], sets_down, before, after))

    # Trim overlaps so reps don't share samples.
    clipped = []
    for a, b in out:
        if clipped and a < clipped[-1][1]:
            a = clipped[-1][1]
        clipped.append((a, min(b, n)))
    return [(a, b) for a, b in clipped if b > a]
