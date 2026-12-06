"""Everything that depends on which lift a capture is."""

import re
from pathlib import Path

import numpy as np

LIFTS = ("bench", "squat", "deadlift")

# Filenames look like "squat_pause_140x4_1_20260820_...": lift, optional tags, kg x reps.
NAME = re.compile(r"^(bench|squat|deadlift)(?:_[a-z]+)*_[\d.]+x(\d+)")

# Watch-to-bar offset in the watch's own frame, metres (tape-measured).
WRIST_OFFSET_M = {
    "bench": np.array([-0.09, 0.0, 0.03]),
    "deadlift": np.array([-0.09, 0.0, 0.03]),
    "squat": np.array([-0.05, 0.0, -0.04]),
}

# Plausible vertical range of motion per rep, metres.
ROM_M = {"bench": (0.20, 0.35), "squat": (0.45, 0.76), "deadlift": (0.40, 0.61)}

# Axes (world x, y, z) that get a quadratic rather than a linear detrend. Both horizontal axes,
# because the direction of world x is arbitrary (v1 used x only, and only on bench). Not deadlift: its reps
# are cut at floor impacts, and the parabola made it worse.
QUAD_AXES = {"bench": (0, 1), "squat": (0, 1)}

# Fore-aft direction in the watch's frame: this many degrees from the screen normal,
# in the y-z plane. Set by how the hand holds the bar; fitted on bench and deadlift.
FORE_AFT_ANGLE_DEG = {"bench": 23.0, "deadlift": 23.0, "squat": -8.0}


def lift_of(path):
    lift = Path(path).name.split("_")[0]
    if lift not in LIFTS:
        raise ValueError(f"{Path(path).name}: name must start with one of {LIFTS}")
    return lift


# Captures left out of comparisons and the all-captures summary unless asked for by name or tag.
# By tag in the name, then by single capture.
SET_ASIDE = {"ssb": "safety-bar squat: the wrist sits differently, so it isn't comparable with the other squats"}
SET_ASIDE_CAPTURES = {"deadlift_160x6_1_20260818_123507": "deadlift with straps: the watch sat higher up the forearm"}


def set_aside(path):
    """Why a capture is left out by default, from its name or the tags in it, or None."""
    if Path(path).stem in SET_ASIDE_CAPTURES:
        return SET_ASIDE_CAPTURES[Path(path).stem]
    for tag in Path(path).name.split("_")[1:]:
        if tag in SET_ASIDE:
            return SET_ASIDE[tag]
    return None


def expected_reps(path):
    m = NAME.match(Path(path).name)
    return int(m.group(2)) if m else None


def rom_warnings(lift, roms_m):
    lo, hi = ROM_M[lift]
    out = []
    for i, r in enumerate(roms_m, start=1):
        if r > hi:
            out.append(f"rep {i}: vertical ROM {r * 100:.1f} cm is above the {hi * 100:.0f} cm {lift} bound")
        elif r < lo:
            out.append(f"rep {i}: vertical ROM {r * 100:.1f} cm is below the {lo * 100:.0f} cm {lift} floor")
    return out
