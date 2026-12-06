"""Choose the fore-aft display axis and project each rep onto (fore-aft, vertical)."""

import numpy as np
from scipy.spatial.transform import Rotation

AXIS_TOLERANCE_DEG = 20.0
# More horizontal spread than this, in any direction, is drift: the most any video has shown is 16 cm. Below it,
# the spread says nothing; it doesn't follow the video's fore-aft movement.
MAX_EXCURSION_M = 0.20


def fore_aft_axis(quat, bounds, angle_deg):
    """Horizontal fore-aft direction from the watch's attitude during the reps.

    In the watch's own frame, fore-aft is angle_deg from the screen normal, in the
    y-z plane. Rotate that direction into the world at every sample, keep its
    horizontal part, and take the dominant direction. It uses attitude only, not
    position, so drift can't move it. The sign makes it point into the screen.
    """
    # every sample inside a rep
    inside = np.zeros(len(quat), dtype=bool)
    for start, stop in bounds:
        inside[start:stop] = True
    if not inside.any():
        raise ValueError("needs at least one rep window")

    phi = np.deg2rad(angle_deg)
    # fore-aft in the watch's frame
    body = np.array([0.0, np.sin(phi), np.cos(phi)])
    # keep only the horizontal portion of the sample's in the world coordinates
    world = Rotation.from_quat(quat[inside], scalar_first=True).apply(np.tile(body, (int(inside.sum()), 1)))[:, :2]

    # normalise and drop any sample with a vector pointed straight vertically
    norms = np.linalg.norm(world, axis=1, keepdims=True)
    keep = norms[:, 0] > 1e-9
    if not keep.any():
        raise ValueError("the fore-aft direction is vertical throughout")
    world = world[keep] / norms[keep]

    # get average direction using eigenvectors
    _, vectors = np.linalg.eigh(world.T @ world / len(world))
    axis = vectors[:, -1]
    if float(world.mean(axis=0) @ axis) > 0.0:
        axis = -axis
    return axis


def principal_axis(reps):
    """Direction of most horizontal motion, the ratio of the two variances, and the excursion along it."""
    xy = np.concatenate(reps)[:, :2] # pool reps
    # finds axis with maximal variance using the eigenvector of the covariance matrix
    values, vectors = np.linalg.eigh(np.atleast_2d(np.cov(xy, rowvar=False)))
    axis = vectors[:, -1]
    ratio = float(values[-1] / values[0]) if values[0] > 0 else np.inf
    along = xy @ axis
    return axis, ratio, float(along.max() - along.min())


def project_to_plane(reps, axis):
    axis = axis[:2] / np.linalg.norm(axis[:2])
    return [np.column_stack([rep[:, :2] @ axis, rep[:, 2]]) for rep in reps]


def min_ratio(n_reps):
    """Variance ratio needed to pin the axis to within AXIS_TOLERANCE_DEG with n_reps reps."""
    k = np.deg2rad(AXIS_TOLERANCE_DEG) * np.sqrt(n_reps)
    root = (1.0 + np.sqrt(1.0 + 4.0 * k * k)) / (2.0 * k)
    return float(root * root)


def confidence_reasons(ratio, excursion, n_reps, pca_axis_used):
    """Why the path can't be trusted; empty if it can.

    The ratio only says how well the PCA axis is pinned down, so it is checked only when that axis is the one used.
    The attitude axis has no such check: nothing tried so far (such as how much its direction wanders during the
    reps) follows the error against the video.
    """
    reasons = []
    want = min_ratio(n_reps)
    if pca_axis_used and ratio < want:
        reasons.append(f"PCA axis ratio {ratio:.1f} is below the {want:.1f} needed with {n_reps} rep(s)")
    if excursion > MAX_EXCURSION_M:
        reasons.append(f"horizontal spread {excursion * 100:.1f} cm is more than any video has shown; it's drift")
    return reasons
