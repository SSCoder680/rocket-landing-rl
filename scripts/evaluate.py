"""Evaluate every trained model with the reward wrapper OFF."""

import json

from stable_baselines3 import PPO

from rocket_landing import config
from rocket_landing.evaluation import evaluate, model_policy, summarize
from rocket_landing.training import run_name


def main() -> None:
    config.SCORES_DIR.mkdir(parents=True, exist_ok=True)
    for experiment in config.EXPERIMENTS:
        for seed in config.TRAIN_SEEDS:
            name = run_name(experiment, seed)
            model = PPO.load(config.MODELS_DIR / f"{name}.zip", device="cpu")
            summary = summarize(evaluate(model_policy(model))).to_dict()
            (config.SCORES_DIR / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(
                f"{name:22s} score {summary['mean_score']:7.1f} +/- {summary['std_score']:5.1f}  "
                f"landed {summary['landing_rate']:4.0%}  timed out {summary['timeout_rate']:4.0%}  "
                f"length {summary['mean_length']:4.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
