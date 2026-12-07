"""Evaluation in the plain environment, with no reward wrapper."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from rocket_landing import config

Policy = Callable[[np.ndarray], int]

LEFT_LEG, RIGHT_LEG = 6, 7


@dataclass(frozen=True)
class Episode:
    """What happened in one evaluation episode."""

    score: float
    length: int
    outcome: str  # "landed", "crashed" or "timed_out"
    on_pad: bool  # landed between the flags
    airborne_fraction: float  # share of frames with neither leg touching


@dataclass(frozen=True)
class Summary:
    """Statistics over a set of episodes. Rates are fractions from 0 to 1."""

    episodes: int
    mean_score: float
    std_score: float
    landing_rate: float
    pad_landing_rate: float
    crash_rate: float
    timeout_rate: float
    mean_length: float
    airborne_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify(terminated: bool, final_reward: float) -> str:
    """Name an episode's ending.

    LunarLander ends with exactly +100 when the lander comes to rest and -100
    when it crashes or leaves the screen. Anything else that stops the episode is
    the 1000-frame time limit.
    """
    if not terminated:
        return "timed_out"
    return "landed" if final_reward == 100 else "crashed"


def run_episode(env: gym.Env, policy: Policy, seed: int) -> Episode:
    """Play one episode and record its result."""
    obs, _ = env.reset(seed=seed)
    score, length, airborne = 0.0, 0, 0
    terminated = truncated = False
    reward = 0.0
    while not (terminated or truncated):
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        score += float(reward)
        length += 1
        airborne += int(not (obs[LEFT_LEG] or obs[RIGHT_LEG]))

    outcome = classify(terminated, float(reward))
    on_pad = outcome == "landed" and abs(float(obs[0])) <= config.PAD_HALF_WIDTH
    return Episode(score, length, outcome, on_pad, airborne / length)


def summarize(episodes: list[Episode]) -> Summary:
    """Aggregate a non-empty list of episodes."""
    if not episodes:
        raise ValueError("Cannot summarize zero episodes")
    scores = np.array([e.score for e in episodes])
    return Summary(
        episodes=len(episodes),
        mean_score=float(scores.mean()),
        std_score=float(scores.std()),
        landing_rate=float(np.mean([e.outcome == "landed" for e in episodes])),
        pad_landing_rate=float(np.mean([e.on_pad for e in episodes])),
        crash_rate=float(np.mean([e.outcome == "crashed" for e in episodes])),
        timeout_rate=float(np.mean([e.outcome == "timed_out" for e in episodes])),
        mean_length=float(np.mean([e.length for e in episodes])),
        airborne_fraction=float(np.mean([e.airborne_fraction for e in episodes])),
    )


def evaluate(
    policy: Policy,
    episodes: int = config.EVAL_EPISODES,
    seed: int = config.EVAL_SEED,
) -> list[Episode]:
    """Run ``policy`` on a fixed set of terrains using the built-in reward only.

    This function builds its own environment on purpose: callers cannot hand it a
    wrapped one, so shaped reward can never leak into a reported score.
    """
    env = gym.make(config.ENV_ID)
    try:
        return [run_episode(env, policy, seed + i) for i in range(episodes)]
    finally:
        env.close()


def random_policy(seed: int) -> Policy:
    """A policy that ignores the observation and picks uniformly at random."""
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(4))


def model_policy(model: Any) -> Policy:
    """Wrap a Stable-Baselines3 model so it always takes its preferred action."""
    return lambda obs: int(model.predict(obs, deterministic=True)[0])
