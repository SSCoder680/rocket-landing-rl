"""Retrain the baseline (seed 0), saving the agent at several points on the way.

Each snapshot is evaluated like any other agent, and the results are stored next
to it so the visual demo can show how good that stage really is.
"""

import json
import tempfile
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from rocket_landing import config
from rocket_landing.evaluation import evaluate, model_policy, summarize
from rocket_landing.training import train

SNAPSHOT_DIR = config.ROOT / "demo" / "snapshots"


class SnapshotSaver(BaseCallback):
    """Saves the model each time training passes one of the requested steps."""

    def __init__(self, steps: tuple[int, ...], directory: Path) -> None:
        super().__init__()
        self.pending = sorted(steps)
        self.directory = directory

    def _save_due(self, finished: bool = False) -> None:
        # The last snapshot waits for the end, so it includes the final update.
        while self.pending and (
            finished
            or self.pending[0] <= min(self.num_timesteps, config.TOTAL_TIMESTEPS - 1)
        ):
            self.model.save(self.directory / f"step_{self.pending.pop(0)}.zip")

    def _on_training_start(self) -> None:
        self._save_due()  # step 0: the untrained network

    def _on_step(self) -> bool:
        self._save_due()
        return True

    def _on_training_end(self) -> None:
        self._save_due(finished=True)


def main() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    saver = SnapshotSaver(config.SNAPSHOT_STEPS, SNAPSHOT_DIR)
    with tempfile.TemporaryDirectory() as scratch:  # leave published results alone
        train("baseline", 0, models_dir=Path(scratch), curves_dir=Path(scratch), callback=saver)

    summaries = []
    for step in config.SNAPSHOT_STEPS:
        model = PPO.load(SNAPSHOT_DIR / f"step_{step}.zip", device="cpu")
        summary = summarize(evaluate(model_policy(model))).to_dict()
        summaries.append({"step": step, **summary})
        print(
            f"step {step:>9,}: score {summary['mean_score']:7.1f}, "
            f"landed {summary['landing_rate']:4.0%}, crashed {summary['crash_rate']:4.0%}, "
            f"timed out {summary['timeout_rate']:4.0%}"
        )
    (SNAPSHOT_DIR / "snapshots.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
