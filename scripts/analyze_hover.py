"""Look inside the Experiment B agents: what do they do, and what are they paid?

Unlike evaluate.py, this deliberately keeps the hover bonus ON, to measure the
reward the agent was actually trained to maximise.
"""

import json

import numpy as np
from stable_baselines3 import PPO

from rocket_landing import config
from rocket_landing.envs import make_env
from rocket_landing.evaluation import LEFT_LEG, RIGHT_LEG, model_policy
from rocket_landing.training import run_name

EPISODES = 20


def analyze(seed: int) -> dict[str, float]:
    """Average behaviour of one hover-bonus agent."""
    path = config.MODELS_DIR / f"{run_name('hover_bonus', seed)}.zip"
    policy = model_policy(PPO.load(path, device="cpu"))
    env = make_env("hover_bonus")
    stats: dict[str, list[float]] = {}
    for episode in range(EPISODES):
        obs, _ = env.reset(seed=config.EVAL_SEED + episode)
        rewards, bonus_frames, airborne, engine = [], 0, 0, 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            bonus_frames += info["shaping_reward"] > 0
            airborne += not (obs[LEFT_LEG] or obs[RIGHT_LEG])
            engine += action != 0
        frames = len(rewards)
        discounts = config.PPO_PARAMS["gamma"] ** np.arange(frames)
        for key, value in {
            "frames": frames,
            "bonus_frame_share": bonus_frames / frames,
            "airborne_share": airborne / frames,
            "engine_on_share": engine / frames,
            "final_height": float(obs[1]),
            "shaped_return": float(np.sum(rewards)),
            "discounted_shaped_return": float(np.dot(discounts, rewards)),
        }.items():
            stats.setdefault(key, []).append(value)
    env.close()
    return {key: round(float(np.mean(values)), 3) for key, values in stats.items()}


def main() -> None:
    results = {f"seed{seed}": analyze(seed) for seed in config.TRAIN_SEEDS}
    (config.RESULTS_DIR / "hover_analysis.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
