"""PPO training."""

import csv
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from rocket_landing import config
from rocket_landing.envs import env_factory


def run_name(experiment: str, seed: int) -> str:
    """Name shared by a run's model, curve and score files."""
    return f"{experiment}_seed{seed}"


class CurveLogger(BaseCallback):
    """Collects (timestep, score, length) for every finished training episode."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[int, float, int]] = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:  # added by Monitor when an episode ends
                episode = info["episode"]
                self.rows.append((self.num_timesteps, episode["r"], episode["l"]))
        return True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["timesteps", "score", "length"])
            writer.writerows(self.rows)


def train(
    experiment: str,
    seed: int,
    timesteps: int = config.TOTAL_TIMESTEPS,
    models_dir: Path = config.MODELS_DIR,
    curves_dir: Path = config.CURVES_DIR,
    wrapper_kwargs: dict[str, Any] | None = None,
    callback: BaseCallback | None = None,
) -> Path:
    """Train one agent, save its model and training curve, return the model path."""
    # The networks are tiny, so one thread is fastest and lets runs share a CPU.
    torch.set_num_threads(1)
    factory = env_factory(experiment, **(wrapper_kwargs or {}))
    env = DummyVecEnv([factory for _ in range(config.N_ENVS)])
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **config.PPO_PARAMS)
    logger = CurveLogger()
    callbacks = [logger] if callback is None else [logger, callback]
    model.learn(total_timesteps=timesteps, callback=callbacks)
    env.close()

    name = run_name(experiment, seed)
    model_path = models_dir / f"{name}.zip"
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    logger.save(curves_dir / f"{name}.csv")
    return model_path
