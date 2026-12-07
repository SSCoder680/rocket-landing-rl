"""Each wrapper must add exactly the intended reward to hand-made inputs."""

from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from rocket_landing.wrappers import (
    HoverBonusWrapper,
    ImprovementRewardWrapper,
    TimePenaltyWrapper,
)

BASE_REWARD = 2.0


def observation(vx: float = 0.0, vy: float = 0.0, angle: float = 0.0) -> np.ndarray:
    obs = np.zeros(8, dtype=np.float32)
    obs[2], obs[3], obs[4] = vx, vy, angle
    return obs


class ScriptedEnv(gym.Env):
    """Replays a fixed list of observations and always pays ``BASE_REWARD``."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, observations: list[np.ndarray]) -> None:
        self.observations = observations
        self.index = 0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        self.index = 0
        return self.observations[0], {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.index += 1
        return self.observations[self.index], BASE_REWARD, False, False, {}


def rewards(env: gym.Env) -> list[float]:
    env.reset()
    steps = len(env.unwrapped.observations) - 1
    return [env.step(0)[1] for _ in range(steps)]


def test_time_penalty_subtracts_a_constant() -> None:
    env = TimePenaltyWrapper(ScriptedEnv([observation()] * 3), penalty=0.25)
    assert rewards(env) == pytest.approx([1.75, 1.75])


@pytest.mark.parametrize(
    ("obs", "extra"),
    [
        (observation(), 1.0),  # level and motionless
        (observation(vx=0.1, vy=-0.1, angle=-0.05), 1.0),  # within both limits
        (observation(angle=0.5), 0.0),  # tilted right
        (observation(angle=-0.5), 0.0),  # tilted left
        (observation(vy=-0.9), 0.0),  # falling fast
        (observation(vx=0.15, vy=0.15), 0.0),  # each part is small, total is not
    ],
)
def test_hover_bonus_requires_upright_and_slow(obs: np.ndarray, extra: float) -> None:
    env = HoverBonusWrapper(ScriptedEnv([observation(), obs]), bonus=1.0)
    assert rewards(env) == pytest.approx([BASE_REWARD + extra])


def test_improvement_pays_for_change_and_charges_each_frame() -> None:
    script = [observation(vy=-1.0), observation(vy=-0.5), observation(vy=-0.5), observation(vy=-0.8)]
    env = ImprovementRewardWrapper(ScriptedEnv(script), scale=10.0, frame_cost=0.1)
    assert rewards(env) == pytest.approx(
        [
            BASE_REWARD + 5.0 - 0.1,  # slowed by 0.5
            BASE_REWARD - 0.1,  # unchanged: only the frame cost
            BASE_REWARD - 3.0 - 0.1,  # sped up by 0.3
        ],
        abs=1e-5,
    )


def test_improvement_cannot_be_farmed_by_oscillating() -> None:
    """Speeding up and slowing down again nets zero, minus the frame costs."""
    script = [observation(vy=-0.5)] + [observation(vy=-1.0), observation(vy=-0.5)] * 10
    env = ImprovementRewardWrapper(ScriptedEnv(script), scale=10.0, frame_cost=0.1)
    shaped = sum(rewards(env)) - BASE_REWARD * 20
    assert shaped == pytest.approx(-0.1 * 20, abs=1e-5)


def test_improvement_forgets_the_previous_episode_on_reset() -> None:
    env = ImprovementRewardWrapper(
        ScriptedEnv([observation(vy=-1.0), observation(vy=-0.5)]), scale=10.0, frame_cost=0.0
    )
    assert rewards(env) == pytest.approx(rewards(env))


def test_shaping_amount_is_reported_in_info() -> None:
    env = TimePenaltyWrapper(ScriptedEnv([observation()] * 2), penalty=0.25)
    env.reset()
    assert env.step(0)[4]["shaping_reward"] == pytest.approx(-0.25)
