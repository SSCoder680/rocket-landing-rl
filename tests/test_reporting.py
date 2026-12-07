"""Combining seeds gives the same numbers as pooling the raw episodes."""

from pathlib import Path

import numpy as np
import pytest

from rocket_landing.reporting import binned_curve, pool_seeds


def test_pooled_std_matches_all_episodes_together() -> None:
    first, second = np.array([10.0, 20.0, 60.0]), np.array([100.0, 110.0, 180.0])
    summaries = [
        {"episodes": 3, "mean_score": s.mean(), "std_score": s.std(), "landing_rate": rate}
        for s, rate in ((first, 0.0), (second, 1.0))
    ]
    pooled = pool_seeds(summaries)
    everything = np.concatenate([first, second])
    assert pooled["mean_score"] == pytest.approx(everything.mean())
    assert pooled["std_score"] == pytest.approx(everything.std())
    assert pooled["landing_rate"] == pytest.approx(0.5)


def test_binned_curve_averages_and_fills_gaps(tmp_path: Path) -> None:
    log = tmp_path / "run.csv"
    log.write_text("timesteps,score,length\n100,1,10\n200,3,10\n60000,8,10\n")
    curve = binned_curve(log, "score", total=75_000)
    assert curve == pytest.approx([2.0, 5.0, 8.0])
