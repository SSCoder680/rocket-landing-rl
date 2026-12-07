"""Smoke test: a very short training run produces a model and a curve."""

from pathlib import Path

from stable_baselines3 import PPO

from rocket_landing.training import train


def test_short_training_run_writes_outputs(tmp_path: Path) -> None:
    model_path = train("baseline", seed=0, timesteps=1, models_dir=tmp_path, curves_dir=tmp_path)
    assert model_path.exists()
    PPO.load(model_path, device="cpu")
    header = (tmp_path / "baseline_seed0.csv").read_text().splitlines()[0]
    assert header == "timesteps,score,length"
