"""Watch a trained agent fly in a live window. No training needed.

Examples:
    python scripts/watch.py
    python scripts/watch.py --experiment hover_bonus --episodes 1
"""

import argparse

from stable_baselines3 import PPO

from rocket_landing import config
from rocket_landing.envs import make_env
from rocket_landing.evaluation import model_policy, run_episode

DEMO_DIR = config.ROOT / "demo"  # committed copies of the training seed 0 agents


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiment", choices=config.EXPERIMENTS, default="baseline")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--terrain-seed", type=int, default=config.EVAL_SEED)
    args = parser.parse_args()

    model = PPO.load(DEMO_DIR / f"{args.experiment}.zip", device="cpu")
    # The built-in reward is used, so the printed score matches the results table.
    env = make_env("baseline", render_mode="human")
    try:
        for i in range(args.episodes):
            episode = run_episode(env, model_policy(model), args.terrain_seed + i)
            print(
                f"Episode {i + 1}: {episode.outcome.replace('_', ' ')}, "
                f"score {episode.score:.1f}, {episode.length} frames",
                flush=True,
            )
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
