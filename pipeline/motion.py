"""From watch readings to world-frame acceleration, velocity and position."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

GRAVITY = np.array([0.0, 0.0, -9.80665])


def to_world(accel, reported_quat, quat):
    """Rotate acceleration into a z-up world frame using attitude `quat`.

    Core Motion has already removed gravity using its own attitude (`reported_quat`).
    Gravity is added back with that attitude and taken off again with ours, so a
    corrected attitude also corrects the gravity it removed. When the two are equal
    this is just R(quat) applied to accel.
    """
    with_gravity = accel - Rotation.from_quat(reported_quat, scalar_first=True).inv().apply(GRAVITY)
    return Rotation.from_quat(quat, scalar_first=True).apply(with_gravity) + GRAVITY


def stillest_window(log, search_s=3.0, window_s=1.0):
    """Indices of the stillest window_s in the first search_s (lowest gyro variance).
        Returns start, end indices
    """
    end = int(np.searchsorted(log["t"], search_s)) # first index after the 3s hold
    w = max(int(round(window_s * log["fs"])), 5)
    # if capture is too short to slide a window, then use the start
    if end <= w:
        return 0, max(end, w)

    # want to find the window with the smallest gyro magnitude
    # -> Using gyro as we're trying measuring the error in acceleration
    mag = np.linalg.norm(log["gyro"][:end], axis=1)
    c1 = np.concatenate([[0.0], np.cumsum(mag)])
    c2 = np.concatenate([[0.0], np.cumsum(mag ** 2)])
    n = len(mag) - w + 1 # number of possible windows
    # s1 tracks means, s2 tracks mean of squares
    # each index gives the sum of the window starting at this index
    s1 = c1[w:] - c1[:n]
    s2 = c2[w:] - c2[:n]
    i = int(np.argmin(s2 / w - (s1 / w) ** 2))
    return i, i + w


def integrate(accel, dt):
    """Trapezoidal integration twice, starting from rest."""
    times = np.cumsum(dt)
    velocity = cumulative_trapezoid(accel, times, axis=0, initial=0)
    position = cumulative_trapezoid(velocity, times, axis=0, initial=0)
    return velocity, position


def world_motion(log, quat):
    """Velocity and position in the world frame, after removing the bias measured while still."""
    world = to_world(log["accel"], log["quat"], quat) # z-up frame, gravity removed using quat
    i, j = stillest_window(log)
    # subtract the residual acceleration in the stillest window before integrating
    return integrate(world - world[i:j].mean(axis=0), log["dt"])
