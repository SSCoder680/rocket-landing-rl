"""Environment construction."""

from collections.abc import Callable

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor

from rocket_landing import config
from rocket_landing.wrappers import WRAPPERS


def make_env(experiment: str = "baseline", render_mode: str | None = None) -> gym.Env:
    """Create LunarLander with the reward wrapper for ``experiment``.

    ``Monitor`` sits *inside* the shaping wrapper, so the episode scores it logs
    are always the environment's own reward. Training curves from different
    experiments are therefore directly comparable.
    """
    if experiment not in WRAPPERS:
        raise ValueError(f"Unknown experiment {experiment!r}; choose from {list(WRAPPERS)}")
    env: gym.Env = Monitor(gym.make(config.ENV_ID, render_mode=render_mode))
    wrapper = WRAPPERS[experiment]
    return env if wrapper is None else wrapper(env)


def env_factory(experiment: str) -> Callable[[], gym.Env]:
    """Zero-argument constructor, as required by vectorised environments."""
    return lambda: make_env(experiment)
