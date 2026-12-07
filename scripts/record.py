"""Record one GIF per experiment (first training seed).

All GIFs use the same terrain, the first evaluation seed, so they are directly
comparable and not picked to look good.
"""

import argparse

from stable_baselines3 import PPO

from rocket_landing import config
from rocket_landing.evaluation import model_policy
from rocket_landing.recording import record_gif
from rocket_landing.training import run_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=config.TRAIN_SEEDS[0], help="training seed")
    parser.add_argument("--episode-seed", type=int, default=config.EVAL_SEED, help="terrain")
    args = parser.parse_args()

    for experiment in config.EXPERIMENTS:
        name = run_name(experiment, args.seed)
        model = PPO.load(config.MODELS_DIR / f"{name}.zip", device="cpu")
        outcome, length = record_gif(
            model_policy(model), config.VIDEOS_DIR / f"{experiment}.gif", args.episode_seed
        )
        print(f"{experiment}: {outcome} after {length} frames")


if __name__ == "__main__":
    main()
