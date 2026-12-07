"""Every tunable setting in the project lives in this file."""

from pathlib import Path
from typing import Any

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CURVES_DIR = RESULTS_DIR / "curves"
SCORES_DIR = RESULTS_DIR / "scores"
PLOTS_DIR = RESULTS_DIR / "plots"
VIDEOS_DIR = RESULTS_DIR / "videos"

# --- Environment -------------------------------------------------------------
ENV_ID = "LunarLander-v3"
SOLVED_SCORE = 200.0
# The landing pad spans this far either side of x = 0, in observation units.
PAD_HALF_WIDTH = 0.2

# --- Training ----------------------------------------------------------------
TOTAL_TIMESTEPS = 1_000_000
TRAIN_SEEDS = (0, 1, 2)
N_ENVS = 16  # environments stepped side by side to collect experience

# Based on the tuned LunarLander settings in RL Baselines3 Zoo.
PPO_PARAMS: dict[str, Any] = {
    "n_steps": 1024,  # steps per environment between policy updates
    "batch_size": 64,
    "n_epochs": 4,  # passes over each batch of experience
    "gamma": 0.999,  # discount: close to 1, so far-off rewards still matter
    "gae_lambda": 0.98,
    "ent_coef": 0.01,  # small bonus for staying exploratory
}

# --- Evaluation --------------------------------------------------------------
EVAL_EPISODES = 100
# Episode i is reset with EVAL_SEED + i, so every agent faces the same terrains.
EVAL_SEED = 10_000

# --- Learning snapshots (for the visual demo) --------------------------------
# Training timesteps at which the baseline agent is saved. 0 is untrained.
SNAPSHOT_STEPS = (0, 150_000, 300_000, 600_000, TOTAL_TIMESTEPS)

# --- Reward shaping ----------------------------------------------------------
# Experiment A: subtracted on every frame.
TIME_PENALTY = 0.05

# Experiment B: paid on every frame where the lander is upright AND slow.
HOVER_BONUS = 1.0
UPRIGHT_MAX_ANGLE = 0.1  # radians (about 6 degrees)
SLOW_MAX_SPEED = 0.2  # length of the (vx, vy) observation vector
# Follow-up to B: other bonus sizes to try (see scripts/sweep_hover.py).
HOVER_BONUS_SWEEP = (0.1,)

# Experiment C: pay for getting steadier, charge for every frame.
IMPROVEMENT_SCALE = 10.0
FRAME_COST = 0.05

# --- Experiments -------------------------------------------------------------
EXPERIMENTS = ("baseline", "time_penalty", "hover_bonus", "improvement")
LABELS = {
    "random": "Random actions",
    "baseline": "PPO, built-in reward",
    "time_penalty": "A: time penalty",
    "hover_bonus": "B: hover bonus",
    "improvement": "C: improvement reward",
}
