"""The scoreboard's arithmetic, and a hidden-window run of the dashboard."""

import numpy as np
import pytest

from rocket_landing.dashboard import Dashboard, Scoreboard, fly, restyle
from rocket_landing.evaluation import random_policy


def test_scoreboard_tallies_outcomes() -> None:
    board = Scoreboard()
    for outcome, score in (("landed", 250.0), ("crashed", -100.0), ("landed", 150.0)):
        board.add(outcome, score)
    assert board.attempts == 3
    assert board.count("landed") == 2
    assert board.count("timed_out") == 0
    assert board.landing_rate == pytest.approx(2 / 3)
    assert board.average == pytest.approx(100.0)
    assert board.best == 250.0


def test_empty_scoreboard_is_all_zero() -> None:
    board = Scoreboard()
    assert (board.attempts, board.landing_rate, board.average, board.best) == (0, 0, 0, 0)


def test_restyle_replaces_only_sky_and_ground() -> None:
    frame = np.array([[[0, 0, 0], [255, 255, 255], [128, 102, 230]]], dtype=np.uint8)
    sky = np.full_like(frame, 9)
    styled = restyle(frame, sky)
    assert styled[0, 0].tolist() == [9, 9, 9]
    assert styled[0, 1].tolist() == [128, 130, 142]
    assert styled[0, 2].tolist() == [128, 102, 230]


def test_dashboard_flies_and_records_an_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # no real window
    dashboard = Dashboard()
    dashboard.fast = True
    board = Scoreboard()
    fly(dashboard, random_policy(seed=0), [0], "test", "test", board)
    assert board.attempts == 1
