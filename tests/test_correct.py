"""The drift-tilt cap, and the warning when it is reached."""

from pathlib import Path

import numpy as np

from pipeline import correct, run

RAW = Path(__file__).resolve().parents[1] / "data/raw"
CAPTURE = RAW / "bench_90x4_20260824_140300.csv"
TIGHT = np.deg2rad(0.001)  # far below what this capture fits, so the cap is reached


def test_a_capped_tilt_keeps_its_direction_and_warns(monkeypatch):
    free = run(CAPTURE)["drift_tilt"]
    fit = correct.fit_drift_tilt
    monkeypatch.setattr(correct, "fit_drift_tilt", lambda log, bounds, offset: fit(log, bounds, offset, TIGHT))
    res = run(CAPTURE)

    beta, info = res["drift_tilt"], res["drift_tilt_info"]
    assert info["capped"] and info["fitted_rate"] > TIGHT
    assert np.isclose(np.linalg.norm(beta), TIGHT)
    assert np.allclose(beta / TIGHT, free / np.linalg.norm(free))
    assert any(w.startswith("drift tilt fitted at") for w in res["warnings"])


def test_no_capture_reaches_the_cap():
    for path in sorted(RAW.glob("*.csv")):
        res = run(path)
        assert not res["drift_tilt_info"].get("capped"), path.stem
        assert not any(w.startswith("drift tilt") for w in res["warnings"]), path.stem
