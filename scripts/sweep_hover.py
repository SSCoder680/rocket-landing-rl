"""Does a smaller hover bonus still cause hovering?

Trains Experiment B with each bonus in ``config.HOVER_BONUS_SWEEP``, then
evaluates with the wrapper off. Writes to its own files, so the main results are
left untouched.
"""

import json
from concurrent.futures import ProcessPoolExecutor

from stable_baselines3 import PPO

from rocket_landing import config
from rocket_landing.evaluation import evaluate, model_policy, summarize
from rocket_landing.training import train

SWEEP_DIR = config.RESULTS_DIR / "hover_sweep"


def run(bonus: float, seed: int) -> dict[str, float]:
    """Train and evaluate one agent."""
    path = train(
        "hover_bonus",
        seed,
        models_dir=config.MODELS_DIR / f"hover_sweep_{bonus}",
        curves_dir=SWEEP_DIR / f"bonus_{bonus}",
        wrapper_kwargs={"bonus": bonus},
    )
    policy = model_policy(PPO.load(path, device="cpu"))
    return {"bonus": bonus, "seed": seed, **summarize(evaluate(policy)).to_dict()}


def main() -> None:
    jobs = [(b, s) for b in config.HOVER_BONUS_SWEEP for s in config.TRAIN_SEEDS]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, *zip(*jobs)))
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    (SWEEP_DIR / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        print(
            f"bonus {r['bonus']} seed {r['seed']}: score {r['mean_score']:.1f} "
            f"+/- {r['std_score']:.1f}, landed {r['landing_rate']:.0%}, "
            f"timed out {r['timeout_rate']:.0%}, crashed {r['crash_rate']:.0%}, "
            f"length {r['mean_length']:.0f}, airborne {r['airborne_fraction']:.0%}"
        )


if __name__ == "__main__":
    main()
