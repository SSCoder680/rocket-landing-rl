"""Score an agent that acts at random: the "before" picture."""

import json

from rocket_landing import config
from rocket_landing.evaluation import evaluate, random_policy, summarize


def main() -> None:
    summary = summarize(evaluate(random_policy(seed=0))).to_dict()
    config.SCORES_DIR.mkdir(parents=True, exist_ok=True)
    (config.SCORES_DIR / "random.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
