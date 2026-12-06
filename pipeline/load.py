"""Read a watch capture and check it."""

import numpy as np

G = 9.80665


def load_log(path):
    """Load a capture CSV. Time starts at 0; acceleration is in m/s^2."""
    # reading file, using header row as column names
    raw = np.genfromtxt(path, delimiter=",", names=True)
    t = np.asarray(raw["t"], dtype=float)
    t = t - t[0] # shift time to start at 0

    dt = np.empty_like(t)
    dt[1:] = np.diff(t)
    dt[0] = dt[1] # first sample has no time since previous so we just give it the same as dt[1]

    # The app's phase column (0 opening hold, 1 lifting, 2 closing hold) is missing
    # or empty on older captures.
    phase = None
    if "phase" in raw.dtype.names and np.isfinite(raw["phase"]).all():
        phase = raw["phase"].astype(int)

    return {
        "t": t,
        "dt": dt,
        "fs": float(1.0 / np.median(dt[1:])),
        "quat": np.column_stack([raw["qw"], raw["qx"], raw["qy"], raw["qz"]]),
        # Core Motion reports userAcceleration in g with the opposite sign.
        "accel": -np.column_stack([raw["ax"], raw["ay"], raw["az"]]) * G, # in m/s^2
        "gyro": np.column_stack([raw["gx"], raw["gy"], raw["gz"]]), # in rad/s
        "phase": phase,
    }


def clipped_samples(accel, min_run=2):
    """Samples sitting at an axis's max or min for 2+ samples in a row (sensor railed)."""
    total = 0
    for x in accel.T:
        for extreme in (x.max(), x.min()):
            idx = np.flatnonzero(x == extreme) # get the indices of the extrema
            if len(idx) < min_run:
                continue
            # np.diff(idx) gives gaps between positions and we want the indices where gap isn't one to give the ends of each stretch
            # then use np.diff to give the lengths for each stretch from these
            runs = np.diff(np.r_[-1, np.flatnonzero(np.diff(idx) != 1), len(idx) - 1])
            total += int(runs[runs >= min_run].sum())
    return total


def brief_transients(accel, fs, threshold_g=8.0, min_ms=50.0):
    """Count spikes above threshold_g that are shorter than min_ms."""
    mag = np.linalg.norm(accel, axis=1) / G
    idx = np.flatnonzero(mag > threshold_g)
    if not len(idx):
        return 0, float(mag.max())
    # same trick as in clipped_samples, returns an array of the lengths of each stretch
    lengths = np.diff(np.r_[-1, np.flatnonzero(np.diff(idx) != 1), len(idx) - 1])
    # return the number of stretches where the stretch length is greater than the threshold
    return int((lengths < max(min_ms * fs / 1000.0, 2)).sum()), float(mag.max())


def check_log(log):
    '''Looks for signs that a capture is unreliable. Returns a list of warning messages
    
        5 Checks:
        - Sampling: Does dt vary by more than 15%
        - Quaternions: Are the lengths more than 0.001 from 1
        - Clipping: Are any samples clipped
        - Closing hold: Does phase 2 last less than 2 seconds
        - Spikes: Are there any big spikes in acceleration (common on deadlifts)
    '''
    warnings = []
    dt = log["dt"][1:]
    if dt.std() / dt.mean() > 0.15:
        warnings.append(f"irregular sampling: dt cv = {dt.std() / dt.mean():.2f}")
    if np.abs(np.linalg.norm(log["quat"], axis=1) - 1).max() > 1e-3:
        warnings.append("quaternions not unit norm")

    n = clipped_samples(log["accel"])
    if n:
        warnings.append(f"accelerometer clipped: {n} samples at full scale")

    phase = log["phase"]
    if phase is not None:
        held = float(np.sum(phase == 2)) / log["fs"]
        if held < 2.0:
            warnings.append(f"closing hold only {held:.1f} s")
    elif log["t"][-1] > 5.0:
        tail = log["t"] > log["t"][-1] - 2.0
        if np.linalg.norm(log["gyro"][tail], axis=1).mean() > 0.05:
            warnings.append("no closing hold")

    n, peak = brief_transients(log["accel"], log["fs"])
    if n:
        warnings.append(f"{n} brief high-g spikes (peak {peak:.1f} g); a hard landing can over-read")
    return warnings
