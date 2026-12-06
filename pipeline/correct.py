"""Corrections applied after integration: drift tilt, watch-to-bar offset, per-rep detrend."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .motion import world_motion

MAX_DRIFT_TILT_RAD_S = np.deg2rad(0.10)


def apply_offset(position, quat, offset):
    """Move from the watch to the bar: subtract the offset rotated into the world frame."""
    return position - Rotation.from_quat(quat, scalar_first=True).apply(offset)


def tilt_quat(quat, t, beta, anchor_t):
    """Attitude with a tilt growing at rate beta (rad/s, world frame) from anchor_t removed."""
    tau = np.maximum(t - anchor_t, 0.0)
    return (Rotation.from_rotvec(-np.outer(tau, beta))
            * Rotation.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)


def fit_drift_tilt(log, bounds, offset, max_rate=MAX_DRIFT_TILT_RAD_S):
    """Fit a slowly growing attitude tilt that makes the reps line up best.
    
        A small attitude error that grows through the set leaks more and more gravity
        into horizontal acceleration, so reps drift apart. Nelder-Mead searches the two
        horizontal tilt rates that minimise the spread between reps.
        Returns (beta, info); beta is zero if there are fewer than 2 reps.
    """
    if len(bounds) < 2:
        return np.zeros(3), {"fitted": False}

    t = log["t"]
    anchor_t = float(t[bounds[0][0]])

    # for a tilt rate, apply tilt, integrate the log, apply offsets, detrend, resample
    # return the rms distance of the reps from their average path
    # -> Assume reps will look similar and thus minimise this rms should give the correct tilte rate
    def spread(beta2):
        quat = tilt_quat(log["quat"], t, np.array([beta2[0], beta2[1], 0.0]), anchor_t)
        _, position = world_motion(log, quat)
        reps = detrend_set(apply_offset(position, quat, offset), bounds, t)
        grid = np.stack([
            np.column_stack([np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(r)), r[:, i])
                             for i in range(2)]) for r in reps])
        return float(np.sqrt(((grid - grid.mean(axis=0)) ** 2).sum(axis=2).mean()))

    # find the best tilt rate
    fit = minimize(spread, np.zeros(2), method="Nelder-Mead",
                   options=dict(xatol=1e-5, fatol=1e-7, maxiter=400))
    beta = np.array([fit.x[0], fit.x[1], 0.0])

    # cap rate at 0.1deg/s
    rate = float(np.linalg.norm(beta))
    if rate > max_rate:
        beta = beta * (max_rate / rate)
    return beta, {"fitted": True, "anchor_t": anchor_t, "capped": rate > max_rate, "fitted_rate": rate,
                  "max_rate": max_rate}


def detrend_rep(position, start, stop, t, velocity=None, quad_axes=()):
    """Remove drift from one rep, using the fact that it starts and ends in the same place.

    Linear: subtract a straight line from the start to the end position.
    Quadratic (on quad_axes, when velocity is given): fit a parabola so the end
    velocity also matches the start velocity.
    """
    rep = position[start:stop].copy()
    if len(rep) < 2:
        return rep

    drift = rep[-1] - rep[0] # distance between endpoints
    span = float(t[-1] - t[0])
    if span <= 0:
        return rep

    tau = (t - t[0])[:, None] # get array of times starting at 0
    if velocity is None:
        return rep - (tau / span) * drift

    # for quadratic curve we need a.t^2 + b.t, such that:
    # a.span^2 + b.span = drift
    # end velocity = start velocity thus slope must change by dv
    # -> 2a.span = dv
    vel = velocity[start:stop]
    dv = vel[-1] - vel[0]
    quad = np.zeros(3)
    quad[list(quad_axes)] = 1.0
    a = (dv * quad) / (2.0 * span)
    b = drift / span - (dv * quad) / 2.0
    return rep - (a * tau ** 2 + b * tau)


def detrend_set(position, bounds, t, velocity=None, quad_axes=()):
    """Detrend every rep and shift each to start at the origin."""
    reps = []
    for start, stop in bounds:
        rep = detrend_rep(position, start, stop, t[start:stop], velocity, quad_axes)
        rep -= rep[0]
        reps.append(rep)
    return reps
