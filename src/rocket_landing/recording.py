"""Save an episode as an animated GIF."""

from pathlib import Path

from moviepy import ImageSequenceClip

from rocket_landing import config
from rocket_landing.envs import make_env
from rocket_landing.evaluation import Policy, classify

FRAME_SKIP = 3  # keep every 3rd frame to keep files small
GIF_FPS = round(50 / FRAME_SKIP)  # the simulation runs at 50 frames per second


def record_gif(policy: Policy, path: Path, seed: int = config.EVAL_SEED) -> tuple[str, int]:
    """Record one episode to ``path``. Returns (outcome, length in frames)."""
    env = make_env("baseline", render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    terminated = truncated = False
    reward, length = 0.0, 0
    while not (terminated or truncated):
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        length += 1
        if length % FRAME_SKIP == 0 or terminated or truncated:
            frames.append(env.render())
    env.close()

    frames += [frames[-1]] * GIF_FPS  # hold the final frame for about a second
    path.parent.mkdir(parents=True, exist_ok=True)
    clip = ImageSequenceClip(frames, fps=GIF_FPS).resized(width=400)
    clip.write_gif(str(path), logger=None)
    return classify(terminated, float(reward)), length
