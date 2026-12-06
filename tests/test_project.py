"""The low-confidence label: what it flags, and on which captures."""

from pathlib import Path

from pipeline import project, run

RAW = sorted((Path(__file__).resolve().parents[1] / "data/raw").glob("*.csv"))

# The three sets whose reps spread more than 20 cm horizontally. All three are known to be bad: the strapped
# deadlift (14.9 cm error), deadlift_210x1 (its one rep is the rebound, not the lift), and deadlift_170x4_3.
DRIFTED = ["deadlift_160x6_1_20260818_123507", "deadlift_170x4_3_20260808_122936", "deadlift_210x1_20260815_132206"]


def test_only_the_drifted_sets_are_low_confidence():
    assert [p.stem for p in RAW if not run(p).get("confident", True)] == DRIFTED


def test_ratio_counts_only_when_pca_is_the_axis():
    assert project.confidence_reasons(1.5, 0.10, 4, pca_axis_used=False) == []
    assert project.confidence_reasons(1.5, 0.10, 4, pca_axis_used=True) != []


def test_small_spread_is_not_flagged():
    assert project.confidence_reasons(20.0, 0.03, 4, pca_axis_used=True) == []
    assert project.confidence_reasons(20.0, 0.25, 4, pca_axis_used=False) != []
