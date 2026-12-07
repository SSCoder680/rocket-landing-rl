"""A live window: the simulation on the left, scores and a flight tracker on the right.

The physics and agent are unchanged. Only the picture is restyled and annotated.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pygame

from rocket_landing import config
from rocket_landing.envs import make_env
from rocket_landing.evaluation import Policy, classify

SCENE_SIZE = (900, 600)
PANEL_WIDTH = 330
WINDOW_SIZE = (SCENE_SIZE[0] + PANEL_WIDTH, SCENE_SIZE[1])
FPS = 50  # the simulation's own frame rate
FAST_FORWARD = 4
RESULT_PAUSE_FRAMES = 60  # how long the outcome banner stays up

PANEL = (17, 22, 38)
TEXT = (236, 240, 250)
MUTED = (140, 150, 178)
GOOD = (72, 214, 140)
BAD = (255, 100, 100)
WARN = (255, 190, 80)
OUTCOME_STYLE = {
    "landed": ("LANDED", GOOD),
    "crashed": ("CRASHED", BAD),
    "timed_out": ("OUT OF TIME", WARN),
}
ENGINES = ("off", "left", "MAIN", "right")


@dataclass
class Scoreboard:
    """Running tally of finished episodes."""

    results: list[tuple[str, float]] = field(default_factory=list)

    def add(self, outcome: str, score: float) -> None:
        self.results.append((outcome, score))

    def count(self, outcome: str) -> int:
        return sum(o == outcome for o, _ in self.results)

    @property
    def attempts(self) -> int:
        return len(self.results)

    @property
    def landing_rate(self) -> float:
        return self.count("landed") / self.attempts if self.results else 0.0

    @property
    def average(self) -> float:
        return float(np.mean([s for _, s in self.results])) if self.results else 0.0

    @property
    def best(self) -> float:
        return max((s for _, s in self.results), default=0.0)


@dataclass
class Flight:
    """What the panel shows about the episode in progress."""

    number: int
    score: float = 0.0
    frames: int = 0
    action: int = 0
    obs: np.ndarray = field(default_factory=lambda: np.zeros(8))
    outcome: str | None = None


class QuitRequested(Exception):
    """The user closed the window or pressed Q / Escape."""


def restyle(frame: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Swap the flat black sky and white ground for a night sky and grey moon."""
    out = frame.copy()
    empty = (frame == 0).all(axis=2)
    ground = (frame == 255).all(axis=2)
    out[empty] = sky[empty]
    out[ground] = (128, 130, 142)
    return out


def starry_sky(height: int, width: int) -> np.ndarray:
    """A vertical gradient sprinkled with stars (the same every run)."""
    blend = np.linspace(0.0, 1.0, height)[:, None]
    top, bottom = np.array([6, 8, 24]), np.array([38, 30, 72])
    sky = np.repeat((top + blend * (bottom - top))[:, None, :], width, axis=1)
    rng = np.random.default_rng(7)
    rows, cols = rng.integers(0, height, 140), rng.integers(0, width, 140)
    sky[rows, cols] = rng.integers(120, 255, 140)[:, None]
    return sky.astype(np.uint8)


class Dashboard:
    """Draws the window and handles keyboard input."""

    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Rocket Landing RL")
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        self.clock = pygame.time.Clock()
        self.fonts = {size: pygame.font.Font(None, size) for size in (22, 28, 40, 64, 80)}
        self.sky: np.ndarray | None = None
        self.paused = False
        self.fast = False
        self.skip = False
        self._ticks = 0

    def text(self, value: str, pos: tuple[int, int], size: int = 28,
             color: tuple[int, int, int] = TEXT, center: bool = False) -> None:
        image = self.fonts[size].render(value, True, color)
        rect = image.get_rect(center=pos) if center else image.get_rect(topleft=pos)
        self.screen.blit(image, rect)

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise QuitRequested
            if event.type != pygame.KEYDOWN:
                continue
            if event.key in (pygame.K_q, pygame.K_ESCAPE):
                raise QuitRequested
            if event.key == pygame.K_SPACE:
                self.paused = not self.paused
            if event.key == pygame.K_f:
                self.fast = not self.fast
            if event.key == pygame.K_n:
                self.skip = True

    def draw(self, frame: np.ndarray, title: str, subtitle: str,
             flight: Flight, board: Scoreboard) -> None:
        if self.sky is None:
            self.sky = starry_sky(*frame.shape[:2])
        scene = pygame.surfarray.make_surface(restyle(frame, self.sky).swapaxes(0, 1))
        self.screen.blit(pygame.transform.smoothscale(scene, SCENE_SIZE), (0, 0))

        x = SCENE_SIZE[0] + 22
        pygame.draw.rect(self.screen, PANEL, (SCENE_SIZE[0], 0, PANEL_WIDTH, SCENE_SIZE[1]))
        self.text(title, (x, 18), 40)
        self.text(subtitle, (x, 50), 22, MUTED)

        self.text(f"ATTEMPT {flight.number}", (x, 86), 22, MUTED)
        self.text(f"{flight.score:+.0f}", (x, 106), 80, GOOD if flight.score >= 200 else TEXT)
        self.text("score  (an average of 200 = solved)", (x, 160), 22, MUTED)

        speed = float(np.hypot(flight.obs[2], flight.obs[3]))
        legs = int(flight.obs[6]) + int(flight.obs[7])
        readouts = (
            ("Height", f"{max(float(flight.obs[1]), 0.0):.2f}"),
            ("Speed", f"{speed:.2f}"),
            ("Tilt", f"{round(float(np.degrees(flight.obs[4])))} deg"),
            ("Engine", ENGINES[flight.action]),
            ("Legs down", f"{legs} / 2"),
            ("Time", f"{flight.frames / FPS:.1f} / 20.0 s"),
        )
        for row, (label, value) in enumerate(readouts):
            self.text(label, (x, 192 + row * 25), 28, MUTED)
            self.text(value, (x + 130, 192 + row * 25), 28)

        pygame.draw.line(self.screen, MUTED, (x, 350), (WINDOW_SIZE[0] - 22, 350), 1)
        self.text("TRACKER", (x, 362), 22, MUTED)
        for column, outcome in enumerate(("landed", "crashed", "timed_out")):
            cx = x + 40 + column * 105
            color = OUTCOME_STYLE[outcome][1]
            self.text(str(board.count(outcome)), (cx, 400), 64, color, center=True)
            label = "timed out" if outcome == "timed_out" else outcome
            self.text(label, (cx, 430), 22, MUTED, center=True)
        self.text(f"Landing rate   {board.landing_rate:.0%}", (x, 450), 28)
        average = f"{board.average:+.0f}" if board.results else "-"
        best = f"{board.best:+.0f}" if board.results else "-"
        self.text(f"Average score  {average}", (x, 475), 28)
        self.text(f"Best score     {best}", (x, 500), 28)
        for i, (outcome, _) in enumerate(board.results[-18:]):  # recent history
            pygame.draw.circle(self.screen, OUTCOME_STYLE[outcome][1], (x + 7 + i * 16, 538), 6)
        self.text("SPACE pause   F fast   N next   Q quit", (x, 570), 22, MUTED)

        if flight.outcome:
            label, color = OUTCOME_STYLE[flight.outcome]
            self.text(label, (SCENE_SIZE[0] // 2, 150), 80, color, center=True)
        if self.paused:
            self.text("PAUSED", (SCENE_SIZE[0] // 2, 220), 64, TEXT, center=True)

    def present(self) -> None:
        """Show the frame. In fast mode only every few frames wait for the clock."""
        self._ticks += 1
        pygame.display.flip()
        if not self.fast or self._ticks % FAST_FORWARD == 0:
            self.clock.tick(FPS)


def fly(
    dashboard: Dashboard,
    policy: Policy,
    seeds: list[int],
    title: str,
    subtitle: str,
    board: Scoreboard,
    on_frame: Callable[[], None] | None = None,
) -> None:
    """Fly one episode per terrain seed, updating the window and the scoreboard."""
    env = make_env("baseline", render_mode="rgb_array")
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            flight = Flight(number=board.attempts + 1, obs=obs)
            hold = 0
            dashboard.skip = False
            while hold < RESULT_PAUSE_FRAMES and not dashboard.skip:
                dashboard.handle_events()
                if not dashboard.paused:
                    if flight.outcome is None:
                        flight.action = policy(flight.obs)
                        flight.obs, reward, terminated, truncated, _ = env.step(flight.action)
                        flight.score += float(reward)
                        flight.frames += 1
                        if terminated or truncated:
                            flight.outcome = classify(terminated, float(reward))
                            board.add(flight.outcome, flight.score)
                    else:
                        hold += 1
                dashboard.draw(env.render(), title, subtitle, flight, board)
                dashboard.present()
                if on_frame:
                    on_frame()
    finally:
        env.close()


def default_seeds(count: int, first: int = config.EVAL_SEED) -> list[int]:
    return [first + i for i in range(count)]
