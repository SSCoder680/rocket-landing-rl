# rocket-landing-rl

A PPO agent that learns to land a rocket in Gymnasium's `LunarLander-v3`, plus three
reward-shaping experiments, including one that breaks the agent on purpose.

![Trained PPO agent landing between the flags](results/videos/baseline.gif)

**Headline results** (300 evaluation episodes per PPO row: 3 training seeds × 100
episodes, always scored with the environment's own reward):

| Agent | Mean score | Std dev | Landed | Timed out | Avg length (frames) |
| --- | --- | --- | --- | --- | --- |
| Random actions (100 episodes) | -194.3 | 120.8 | 0% | 0% | 90 |
| PPO, built-in reward | **256.9** | 29.1 | 99% | 1% | 334 |
| A: time penalty | **264.4** | 27.5 | 99% | 0% | 289 |
| B: hover bonus | **24.3** | 159.6 | 33% | 67% | 798 |
| C: improvement reward | **266.9** | 22.7 | 100% | 0% | 301 |

An average of 200 or more counts as solved. Full tables, including crash rate, on-pad
rate and every individual seed, are in [results/results.md](results/results.md).

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/SSCoder680/rocket-landing-rl.git
cd rocket-landing-rl
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

If installing Box2D fails with a `swig` error, run `pip install swig` and retry.

### Watch it fly

No training needed. This opens a window with the live score, flight readouts and a tally
of landings, crashes and timeouts:

![The live dashboard after three landings](results/plots/dashboard.png)

```bash
python scripts/watch.py                              # the baseline agent, 10 attempts
python scripts/watch.py --learning                   # watch it get better in 5 stages
python scripts/watch.py --experiment improvement
python scripts/watch.py --experiment hover_bonus --episodes 1   # the hover bug, about 20 s
```

Keys: SPACE pause, F fast-forward, N next episode, Q quit. Add `--terrain-seed 123` for
different terrain. The agents in `demo/` are the training seed 0 models.

`--learning` flies saved snapshots of one training run (it does not train live), each on
the same terrains. Over 100 evaluation episodes each
([snapshots.json](demo/snapshots/snapshots.json)):

| Training steps | Mean score | Landed | Crashed | Timed out |
| --- | --- | --- | --- | --- |
| 0 (untrained) | -320.6 | 0% | 100% | 0% |
| 150,000 | -161.8 | 0% | 100% | 0% |
| 300,000 | -105.2 | 0% | 37% | 63% |
| 600,000 | 151.5 | 69% | 10% | 21% |
| 1,000,000 | 261.1 | 100% | 0% | 0% |

To regenerate the snapshots: `python scripts/make_snapshots.py`.

### Reproduce the results


```bash
python scripts/random_baseline.py   # the "before" score
python scripts/run_all.py           # train 4 setups x 3 seeds
python scripts/evaluate.py          # score every model, wrappers off
python scripts/make_report.py       # tables and plots
python scripts/record.py            # GIFs
python scripts/analyze_hover.py     # look inside Experiment B
python scripts/sweep_hover.py       # retry B with a smaller bonus
```

`run_all.py` took about 3 minutes on an Apple M5 running 8 training jobs at once; expect
longer on other machines. To train a single agent:
`python scripts/train.py --experiment improvement --seed 1`.

Apart from the four demo agents, trained models are not committed, so run training before
the evaluation and recording scripts. `requirements-lock.txt` holds the exact versions used (Python 3.13). Retraining
baseline seed 0 on the same machine gave an identical training curve; other hardware or
library versions may give somewhat different numbers.

## Layout

```
src/rocket_landing/
  config.py       every setting: timesteps, seeds, PPO parameters, reward values
  wrappers.py     the three reward-shaping wrappers
  envs.py         builds the environment for an experiment
  training.py     PPO training and training-curve logging
  evaluation.py   unshaped evaluation and episode statistics
  reporting.py    tables and plots
  recording.py    GIF export
  dashboard.py    live window with scores and landing tracker
scripts/          command-line entry points
demo/             trained agents and learning snapshots for scripts/watch.py
tests/            pytest suite
results/          scores, curves, plots, GIFs
```

## How it works

### The problem

Each frame the agent sees 8 numbers (position, velocity, angle, spin, and whether each leg
is touching) and picks one of 4 actions: do nothing, or fire the left, main or right
engine. The built-in reward pays for getting closer to the pad, slower and more level,
charges a little for fuel, and ends the episode with +100 for coming to rest or -100 for
crashing. An episode is cut off at 1000 frames.

### PPO in plain language

A small neural network (the **policy**) turns the 8 numbers into a probability for each
action. A second network (the **value function**) estimates how much reward is still to
come from the current state. Training repeats this loop:

1. Play with the current policy and record what happened (here, 16 environments × 1024
   frames).
2. For each action, ask whether things went better or worse than the value function
   expected. That difference is the **advantage**.
3. Make better-than-expected actions more likely and worse ones less likely.
4. Limit how far one update can move the policy. This "clipping" is the *proximal* in
   Proximal Policy Optimization, and it stops one unlucky batch from wrecking the agent.

This project uses the [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
implementation with an `MlpPolicy` and settings based on RL Baselines3 Zoo, trained for
1,000,000 timesteps (rounded up by the library to 1,015,808, a whole number of batches).

### Reward shaping

An agent optimizes the reward it is given, not the intention behind it. **Reward shaping**
adds extra reward to steer learning. Each experiment is a `gymnasium.Wrapper` that changes
only the reward:

| Experiment | Extra reward per frame |
| --- | --- |
| A: time penalty | `-0.05` |
| B: hover bonus | `+1` if `abs(angle) < 0.1` and `speed < 0.2` |
| C: improvement reward | `10 × (steadiness_now - steadiness_before) - 0.05`, where `steadiness = -(speed + abs(angle))` |

C replaces B's bonus; the two are never combined.

## Results

![Training curves for all four setups](results/plots/training_curves.png)

Curves show the built-in reward only, even for agents trained on a shaped one. Training
samples actions randomly from the policy, while evaluation always takes the most likely
one, so curve values and table values differ.

![How evaluation episodes ended](results/plots/outcomes.png)

What the numbers support:

- **PPO solves the task.** All three baseline seeds average above 200 (247 to 262),
  against -194 for random actions.
- **The time penalty (A) may speed up landings, but the evidence is weak.** The average
  episode was 289 frames against 334 for the baseline, but the per-seed ranges overlap
  (265 to 322 against 309 to 369).
- **The hover bonus (B) is clearly harmful.** Two of three seeds never land.
- **The improvement reward (C) avoids the failure.** All three seeds landed in all 100 of
  their episodes. Its mean score is 10 points above the baseline, but seed ranges overlap
  (255 to 276 against 247 to 262), so this is not evidence that it beats the built-in
  reward.

## Reward hacking

![Hover-bonus agent holding still in mid-air](results/videos/hover_bonus.gif)

*Experiment B, seed 0, on the same terrain as the GIF at the top. It stays in the air until
the time limit.*

### What happened

The bonus was meant to encourage a controlled descent: "+1 whenever you are upright and
slow". Two of the three agents learned to collect it by never finishing. Measured over 20
episodes each, with the bonus left on
([results/hover_analysis.json](results/hover_analysis.json)); the last column is the
100-episode evaluation with the bonus off:

| Hover-bonus agent | Frames per episode | Time airborne | Frames earning the bonus | Total shaped reward | Discounted | Built-in score |
| --- | --- | --- | --- | --- | --- | --- |
| Seed 0 (hovers) | 1000 | 100% | 94% | 818 | 513 | -115.1 |
| Seed 1 (hovers) | 1000 | 100% | 93% | 875 | 549 | -56.9 |
| Seed 2 (lands) | 389 | 90% | 56% | 464 | 360 | 244.9 |

### Why it happened

- **Hovering pays more than landing.** The hovering agents collect nearly twice the total
  shaped reward of the one that lands. Landing ends the episode and the stream of bonuses.
- **The discount factor does not save it.** With `gamma = 0.999`, a reward of +1 per frame
  forever is worth about `1 / (1 - 0.999) = 1000`, far more than the +100 for landing.
- **The time limit does not look like an ending.** The agent cannot see a clock, and
  Stable-Baselines3 treats a time-limit cutoff as "the episode would have continued", so
  it credits the hovering agent with future value at the cutoff.

The agent was not malfunctioning. It was doing well at the objective as written.

### How the fix works

Experiment C pays for **change** in steadiness instead of for **being** steady. Summed over
an episode, the differences cancel:

```
(s1 - s0) + (s2 - s1) + ... + (sN - s(N-1)) = sN - s0
```

The total depends on where the lander started and ended, not on how long it took, so
holding still earns nothing and wobbling cannot be farmed. The `-0.05` frame cost then
makes every extra frame a loss. (The cancellation is exact for the plain sum and only
approximate once rewards are discounted.)

### The third seed

Seed 2 received the same flawed reward and learned to land anyway, although hovering would
have paid more. A likely explanation is that this run settled into landing before its
exploration found the hovering strategy, but that has not been tested. It shows why every
experiment here uses several seeds: with only seed 2, the hover bonus would have looked
harmless.

### Follow-up: a smaller bonus

Lowering the bonus from 1.0 to 0.1 per frame, with everything else unchanged, removed the
hovering in all three seeds ([scores](results/hover_sweep/scores.json), wrapper off, 100
episodes each):

| Hover bonus | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 1.0: landed / score | 0% / -115.1 | 0% / -56.9 | 100% / 244.9 |
| 0.1: landed / score | 97% / 243.6 | 100% / 266.8 | 97% / 242.1 |

This fits the arithmetic above: at 0.1, collecting the bonus forever is worth about
`0.1 / (1 - 0.999) = 100`, no more than the landing reward alone, instead of about 1000.
It does not locate the point where hovering starts, and a flat bonus is still exploitable
in principle.

## Design decisions and tradeoffs

- **Evaluate with the wrapper off.** Each wrapper changes what a point means. Scoring all
  agents with the built-in reward is the only fair comparison. `evaluate()` builds its own
  environment so a wrapped one cannot be passed in by mistake.
- **Log true scores during training.** `Monitor` sits inside the shaping wrapper, so
  training curves are comparable too. A test checks this.
- **Report outcomes, not just scores.** Landed, crashed and timed-out rates show *how* an
  agent fails. A mean score of 24 alone would not reveal hovering.
- **Three seeds.** RL training is noisy. Three is enough to expose a split like the one in
  B, but too few for tight statistical claims.
- **Fixed evaluation terrains.** Episode `i` uses seed `10000 + i` for every agent, which
  removes terrain luck from comparisons.
- **Deterministic evaluation.** The agent takes its most likely action, measuring the
  learned policy without exploration noise.
- **Same PPO settings everywhere.** Only the reward differs between experiments. The
  tradeoff is that no experiment was tuned individually.
- **No cherry-picked GIFs.** Each uses training seed 0 on the first evaluation terrain.

## Testing

`pytest` covers the exact reward each wrapper adds on hand-made observations (including
that oscillating cannot farm Experiment C), environment creation and stepping, unshaped
score logging, evaluation output format and repeatability, outcome classification, seed
pooling, curve binning, and a short end-to-end training run. The tests check the code; they
do not assert that training reaches a particular score.

## Limitations and next steps

- Only 3 seeds per setup. Ten or more, with confidence intervals, would help settle whether
  A and C differ from the baseline.
- C changes two things at once (difference-based bonus and frame cost). An ablation with
  each one alone would show which matters.
- Shaping values were barely swept: only the hover bonus was tried at a second size (0.1).
  Values in between would show where hovering starts, and the time penalty and improvement
  scale were each tried once.
- C uses a plain difference. Formal potential-based shaping
  ([Ng, Harada and Russell, 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf))
  uses `gamma × Φ(next) - Φ(current)`, which is proven not to change the optimal policy.
- "Landed" means the lander came to rest. "On pad" checks only its horizontal position.
- Longer training may still improve scores: the curves had not clearly levelled off at
  1,000,000 steps.
- Everything is simulated, in 2D, with perfect sensors and no wind. Next steps would be
  enabling `enable_wind=True` and testing with noisy observations.
