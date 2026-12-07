"""Watch trained agents fly, with live scores and a landing tracker.

Examples:
    python scripts/watch.py                         # trained agent, 10 landings
    python scripts/watch.py --learning              # watch it get better
    python scripts/watch.py --experiment hover_bonus --episodes 1

Keys: SPACE pause, F fast-forward, N next episode, Q quit.
"""

import argparse
import json

from stable_baselines3 import PPO

from rocket_landing import config
from rocket_landing.dashboard import Dashboard, QuitRequested, Scoreboard, default_seeds, fly
from rocket_landing.evaluation import model_policy

DEMO_DIR = config.ROOT / "demo"
SNAPSHOT_DIR = DEMO_DIR / "snapshots"


def watch_agent(dashboard: Dashboard, experiment: str, seeds: list[int]) -> None:
    model = PPO.load(DEMO_DIR / f"{experiment}.zip", device="cpu")
    board = Scoreboard()
    fly(dashboard, model_policy(model), seeds, config.LABELS[experiment],
        "trained agent, seed 0", board)
    report(config.LABELS[experiment], board)


def watch_learning(dashboard: Dashboard, seeds: list[int]) -> None:
    """Fly saved snapshots from one training run on the same terrains.

    The agent is not learning while you watch; each stage is a saved copy.
    """
    stages = json.loads((SNAPSHOT_DIR / "snapshots.json").read_text())
    for number, stage in enumerate(stages, start=1):
        step = stage["step"]
        model = PPO.load(SNAPSHOT_DIR / f"step_{step}.zip", device="cpu")
        title = "Untrained" if step == 0 else f"{step // 1000:,}k steps"
        subtitle = (f"stage {number}/{len(stages)}: lands "
                    f"{stage['landing_rate']:.0%} of 100 tests")
        board = Scoreboard()
        fly(dashboard, model_policy(model), seeds, title, subtitle, board)
        report(title, board)


def report(name: str, board: Scoreboard) -> None:
    print(
        f"{name}: {board.count('landed')}/{board.attempts} landed, "
        f"{board.count('crashed')} crashed, {board.count('timed_out')} timed out, "
        f"average score {board.average:.1f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--experiment", choices=config.EXPERIMENTS, default="baseline")
    mode.add_argument("--learning", action="store_true", help="show training stages in order")
    parser.add_argument("--episodes", type=int, help="attempts (per stage with --learning)")
    parser.add_argument("--terrain-seed", type=int, default=config.EVAL_SEED)
    args = parser.parse_args()

    count = args.episodes or (3 if args.learning else 10)
    seeds = default_seeds(count, args.terrain_seed)
    dashboard = Dashboard()
    try:
        if args.learning:
            watch_learning(dashboard, seeds)
        else:
            watch_agent(dashboard, args.experiment, seeds)
    except (QuitRequested, KeyboardInterrupt):
        print("Stopped.")


if __name__ == "__main__":
    main()
