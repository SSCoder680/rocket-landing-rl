"""The real environment builds, steps and keeps true scores in its logs."""

import pytest

from rocket_landing import config
from rocket_landing.envs import make_env


@pytest.mark.parametrize("experiment", config.EXPERIMENTS)
def test_environment_creates_and_steps(experiment: str) -> None:
    env = make_env(experiment)
    obs, _ = env.reset(seed=0)
    assert env.spec.id == "LunarLander-v3"
    assert env.observation_space.shape == (8,)
    assert env.action_space.n == 4

    obs, reward, terminated, truncated, _ = env.step(0)
    assert env.observation_space.contains(obs)
    assert isinstance(float(reward), float)
    assert not terminated and not truncated
    env.close()


def test_monitor_logs_unshaped_scores() -> None:
    """Training curves must not include the shaping reward."""
    env = make_env("hover_bonus")
    env.reset(seed=0)
    shaped_total, extra_total = 0.0, 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        _, reward, terminated, truncated, info = env.step(0)
        shaped_total += reward
        extra_total += info["shaping_reward"]
    assert info["episode"]["r"] == pytest.approx(shaped_total - extra_total, abs=1e-3)
    env.close()


def test_unknown_experiment_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown experiment"):
        make_env("typo")


def test_reward_values_can_be_overridden() -> None:
    env = make_env("hover_bonus", bonus=0.1)
    assert env.bonus == 0.1
    env.close()
