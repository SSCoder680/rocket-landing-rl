"""Train one agent.

Example: python scripts/train.py --experiment hover_bonus --seed 1
"""

import argparse
import time

from rocket_landing import config
from rocket_landing.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=config.EXPERIMENTS, default="baseline")
    parser.add_argument("--seed", type=int, default=config.TRAIN_SEEDS[0])
    parser.add_argument("--timesteps", type=int, default=config.TOTAL_TIMESTEPS)
    args = parser.parse_args()

    start = time.time()
    path = train(args.experiment, args.seed, args.timesteps)
    print(f"Saved {path} after {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
