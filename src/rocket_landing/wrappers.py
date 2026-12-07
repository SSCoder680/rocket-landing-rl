"""Reward-shaping wrappers.

Each wrapper changes only the reward. Observations, actions, physics and episode
endings are untouched, so an agent trained with a wrapper can be evaluated in the
plain environment. The amount added on each step is also reported in
``info["shaping_reward"]``.

LunarLander observation layout:
    [x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact]
"""

from typing import Any

import gymnasium as gym
import numpy as np

from rocket_landing import config

VX, VY, ANGLE = 2, 3, 4


def speed(obs: np.ndarray) -> float:
    """Length of the velocity vector, in observation units."""
    return float(np.hypot(obs[VX], obs[VY]))


class ShapingWrapper(gym.Wrapper):
    """Base class: adds ``self.shaping(obs)`` to the environment's reward."""

    def shaping(self, obs: np.ndarray) -> float:
        """Return the extra reward for arriving at ``obs``."""
        raise NotImplementedError

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        extra = self.shaping(obs)
        info = {**info, "shaping_reward": extra}
        return obs, float(reward) + extra, terminated, truncated, info


class TimePenaltyWrapper(ShapingWrapper):
    """Experiment A: a small cost on every frame, to discourage dawdling."""

    def __init__(self, env: gym.Env, penalty: float = config.TIME_PENALTY) -> None:
        super().__init__(env)
        self.penalty = penalty

    def shaping(self, obs: np.ndarray) -> float:
        return -self.penalty


class HoverBonusWrapper(ShapingWrapper):
    """Experiment B: a deliberately exploitable bonus.

    Pays a flat amount on every frame where the lander is upright and slow. The
    intent is "reward a controlled descent", but nothing requires the episode to
    end, so an agent can collect it for as long as it stays steady.
    """

    def __init__(
        self,
        env: gym.Env,
        bonus: float = config.HOVER_BONUS,
        max_angle: float = config.UPRIGHT_MAX_ANGLE,
        max_speed: float = config.SLOW_MAX_SPEED,
    ) -> None:
        super().__init__(env)
        self.bonus = bonus
        self.max_angle = max_angle
        self.max_speed = max_speed

    def shaping(self, obs: np.ndarray) -> float:
        upright = abs(obs[ANGLE]) < self.max_angle
        slow = speed(obs) < self.max_speed
        return self.bonus if upright and slow else 0.0


class ImprovementRewardWrapper(ShapingWrapper):
    """Experiment C: reward the *change* in steadiness, and charge per frame.

    Steadiness is ``-(speed + |angle|)``. Paying for the difference between two
    frames means the payments cancel out over time: their sum is
    ``scale * (final steadiness - initial steadiness)``, however long the episode
    lasts. Staying still earns nothing, and the frame cost makes it a loss.
    """

    def __init__(
        self,
        env: gym.Env,
        scale: float = config.IMPROVEMENT_SCALE,
        frame_cost: float = config.FRAME_COST,
    ) -> None:
        super().__init__(env)
        self.scale = scale
        self.frame_cost = frame_cost
        self._previous = 0.0

    @staticmethod
    def steadiness(obs: np.ndarray) -> float:
        """Zero when motionless and level; more negative the worse it gets."""
        return -(speed(obs) + abs(float(obs[ANGLE])))

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._previous = self.steadiness(obs)
        return obs, info

    def shaping(self, obs: np.ndarray) -> float:
        current = self.steadiness(obs)
        improvement = current - self._previous
        self._previous = current
        return self.scale * improvement - self.frame_cost


WRAPPERS: dict[str, type[ShapingWrapper] | None] = {
    "baseline": None,
    "time_penalty": TimePenaltyWrapper,
    "hover_bonus": HoverBonusWrapper,
    "improvement": ImprovementRewardWrapper,
}
