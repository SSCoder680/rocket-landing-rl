"""The evaluation functions return the expected format and values."""

import pytest

from rocket_landing.evaluation import (
    Episode,
    classify,
    evaluate,
    random_policy,
    summarize,
)


def test_evaluate_returns_one_record_per_episode() -> None:
    episodes = evaluate(random_policy(seed=0), episodes=3, seed=0)
    assert len(episodes) == 3
    for episode in episodes:
        assert isinstance(episode, Episode)
        assert episode.length > 0
        assert episode.outcome in {"landed", "crashed", "timed_out"}
        assert 0.0 <= episode.airborne_fraction <= 1.0


def test_evaluate_is_repeatable() -> None:
    first = evaluate(random_policy(seed=0), episodes=2, seed=5)
    second = evaluate(random_policy(seed=0), episodes=2, seed=5)
    assert first == second


def test_summary_format_and_arithmetic() -> None:
    summary = summarize(
        [
            Episode(200.0, 300, "landed", True, 0.8),
            Episode(-100.0, 100, "crashed", False, 1.0),
            Episode(50.0, 1000, "timed_out", False, 0.6),
            Episode(150.0, 200, "landed", False, 0.8),
        ]
    ).to_dict()
    assert set(summary) == {
        "episodes", "mean_score", "std_score", "landing_rate", "pad_landing_rate",
        "crash_rate", "timeout_rate", "mean_length", "airborne_fraction",
    }
    assert summary["episodes"] == 4
    assert summary["mean_score"] == pytest.approx(75.0)
    assert summary["std_score"] == pytest.approx(114.564, abs=1e-3)
    assert summary["landing_rate"] == pytest.approx(0.5)
    assert summary["pad_landing_rate"] == pytest.approx(0.25)
    assert summary["crash_rate"] == pytest.approx(0.25)
    assert summary["timeout_rate"] == pytest.approx(0.25)
    assert summary["mean_length"] == pytest.approx(400.0)


def test_summarize_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        summarize([])


@pytest.mark.parametrize(
    ("terminated", "reward", "outcome"),
    [(True, 100.0, "landed"), (True, -100.0, "crashed"), (False, 0.3, "timed_out")],
)
def test_classify(terminated: bool, reward: float, outcome: str) -> None:
    assert classify(terminated, reward) == outcome
