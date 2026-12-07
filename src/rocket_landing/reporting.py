"""Turn saved curves and scores into tables and plots."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt
import numpy as np

from rocket_landing import config
from rocket_landing.training import run_name

# Each experiment keeps the same colour in every figure.
COLORS = {
    "baseline": "#257de0",
    "time_penalty": "#f47230",
    "hover_bonus": "#00b894",
    "improvement": "#f2a600",
}
OUTCOMES = (
    ("landing_rate", "Landed", "#257de0"),
    ("timeout_rate", "Timed out", "#f47230"),
    ("crash_rate", "Crashed", "#00b894"),
)
CURVE_BIN = 25_000  # timesteps averaged into each point of a training curve


def load_scores(experiment: str, scores_dir: Path = config.SCORES_DIR) -> list[dict]:
    """Evaluation summaries for every training seed of one experiment."""
    paths = [scores_dir / f"{run_name(experiment, s)}.json" for s in config.TRAIN_SEEDS]
    return [json.loads(path.read_text()) for path in paths]


def pool_seeds(summaries: list[dict]) -> dict[str, float]:
    """Combine per-seed summaries that each cover the same number of episodes.

    The pooled standard deviation is that of all episodes taken together, so it
    includes both episode-to-episode and seed-to-seed variation.
    """
    means = np.array([s["mean_score"] for s in summaries])
    stds = np.array([s["std_score"] for s in summaries])
    mean = means.mean()
    pooled = {
        key: float(np.mean([s[key] for s in summaries]))
        for key in summaries[0]
        if key not in ("episodes", "mean_score", "std_score")
    }
    pooled["mean_score"] = float(mean)
    pooled["std_score"] = float(np.sqrt(np.mean(stds**2 + (means - mean) ** 2)))
    pooled["min_seed_mean"] = float(means.min())
    pooled["max_seed_mean"] = float(means.max())
    return pooled


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _stats_cells(s: dict) -> list[str]:
    return [
        f"{s['mean_score']:.1f}",
        f"{s['std_score']:.1f}",
        f"{s['landing_rate']:.0%}",
        f"{s['pad_landing_rate']:.0%}",
        f"{s['timeout_rate']:.0%}",
        f"{s['crash_rate']:.0%}",
        f"{s['mean_length']:.0f}",
    ]


STAT_HEADERS = [
    "Mean score", "Std dev", "Landed", "On pad", "Timed out", "Crashed", "Avg length",
]


def write_tables(results_dir: Path = config.RESULTS_DIR) -> str:
    """Write ``results.md`` (summary and per-seed tables) and return its text."""
    scores_dir = results_dir / "scores"
    random = json.loads((scores_dir / "random.json").read_text())
    header = ["Agent", *STAT_HEADERS]
    summary = [_row(header), _row(["---"] * len(header))]
    summary.append(_row([config.LABELS["random"], *_stats_cells(random)]))

    seed_header = ["Agent", "Seed", *STAT_HEADERS]
    per_seed = [_row(seed_header), _row(["---"] * len(seed_header))]

    for experiment in config.EXPERIMENTS:
        scores = load_scores(experiment, scores_dir)
        summary.append(_row([config.LABELS[experiment], *_stats_cells(pool_seeds(scores))]))
        for seed, score in zip(config.TRAIN_SEEDS, scores):
            per_seed.append(_row([config.LABELS[experiment], str(seed), *_stats_cells(score)]))

    text = "\n".join(
        ["## Summary (all seeds pooled)", "", *summary, "", "## Per seed", "", *per_seed, ""]
    )
    (results_dir / "results.md").write_text(text)
    return text


def binned_curve(path: Path, column: str, total: int = config.TOTAL_TIMESTEPS) -> np.ndarray:
    """Average ``column`` of one training log over fixed-width timestep bins."""
    with path.open() as file:
        rows = list(csv.DictReader(file))
    steps = np.array([int(r["timesteps"]) for r in rows])
    values = np.array([float(r[column]) for r in rows])
    edges = np.arange(0, total + CURVE_BIN, CURVE_BIN)
    binned = np.full(len(edges) - 1, np.nan)
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        inside = (steps > low) & (steps <= high)
        if inside.any():
            binned[i] = values[inside].mean()
    # With long episodes a bin can be empty, so fill it from its neighbours.
    known = ~np.isnan(binned)
    return np.interp(edges[1:], edges[1:][known], binned[known])


def _tidy(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)


def plot_training_curves(path: Path = config.PLOTS_DIR / "training_curves.png") -> None:
    """One panel per quantity: built-in score and episode length over training."""
    steps = np.arange(CURVE_BIN, config.TOTAL_TIMESTEPS + CURVE_BIN, CURVE_BIN) / 1000
    figure, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    panels = (("score", "Episode score (built-in reward)"), ("length", "Episode length (frames)"))
    for axis, (column, label) in zip(axes, panels):
        for experiment in config.EXPERIMENTS:
            runs = np.array(
                [
                    binned_curve(config.CURVES_DIR / f"{run_name(experiment, s)}.csv", column)
                    for s in config.TRAIN_SEEDS
                ]
            )
            color = COLORS[experiment]
            axis.plot(steps, runs.mean(axis=0), color=color, linewidth=2,
                      label=config.LABELS[experiment])
            axis.fill_between(steps, runs.min(axis=0), runs.max(axis=0), color=color,
                              alpha=0.15, linewidth=0)
        axis.set_ylabel(label)
        _tidy(axis)
    axes[0].axhline(config.SOLVED_SCORE, color="#666666", linestyle="--", linewidth=1)
    axes[0].annotate("solved (200)", (steps[0], config.SOLVED_SCORE + 8), color="#666666")
    axes[1].set_xlabel("Training timesteps (thousands)")
    axes[0].legend(frameon=False, loc="lower right")
    figure.suptitle("Training curves: mean of seeds, shaded min to max")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_outcomes(path: Path = config.PLOTS_DIR / "outcomes.png") -> None:
    """How evaluation episodes ended, per experiment."""
    pooled = [pool_seeds(load_scores(e)) for e in config.EXPERIMENTS]
    labels = [config.LABELS[e] for e in config.EXPERIMENTS]
    figure, axis = plt.subplots(figsize=(9, 3.6))
    left = np.zeros(len(labels))
    for key, name, color in OUTCOMES:
        widths = np.array([100 * p[key] for p in pooled])
        axis.barh(labels, widths, left=left, color=color, label=name,
                  edgecolor="white", linewidth=1.5, height=0.65)
        for row, (start, width) in enumerate(zip(left, widths)):
            if width >= 6:  # only label segments with room for the text
                axis.text(start + width / 2, row, f"{width:.0f}%", ha="center", va="center",
                          color="#0b0b0b")
        left += widths
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Share of evaluation episodes (%)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
