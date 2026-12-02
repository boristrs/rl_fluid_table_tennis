RL_fluid_table_tennis
==================

My first trial on a Reinforcement Learning problem for the game Fluid Plasma Pong.
I'm using the HTML replication of the Plasma Pong made by http://anirudhjoshi.github.com/fluid_table_tennis.

This work is currently in progress.

Using PPO, I train and compare different policy models: CnnPolicy (pixel based),
MlpPolicy (game state based), random (baseline).

## Setup

Requires Python 3.10–3.12 and Chrome or Edge (Selenium Manager downloads the
matching driver on first run).

```powershell
uv sync
```

`uv` creates `.venv` and installs `gymnasium`, `stable-baselines3` (with
`torch`), `selenium`, `pillow`, `numpy` and `tensorboard`.

## Environment

`src/RL_mod/gym_env.py` drives the game deterministically through
`src/js/rl_api.js`:

- exact frame stepping (`frame_skip`, default `4` ⇒ 15 Hz decisions),
- one WebDriver round trip per step (no `sleep`, no PNG decoding in state mode),
- complete 28-value state observation, including the fluid velocity at the ball,
- automatic local HTTP server and Chrome/Edge auto-detection.

```python
from RL_mod.gym_env import PlasmaPongEnv

env = PlasmaPongEnv(observation_mode="state")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

## Train

```powershell
uv run python src/RL_mod/PPO_training.py --timesteps 100000
```

Pass `--show` to watch the browser, `--observation-mode pixels` for the CNN
baseline.

## Evaluate

```powershell
uv run python src/RL_mod/evaluate_policies.py --episodes 10
```

## Validate

```powershell
uv run python scripts/validate_policy.py --episodes 100
```

Reports win rate with a 95% Wilson confidence interval, point differential,
collisions, and suck/push usage. It replays the first winning episode, writes
`runs/validation/episode_seedN.gif` plus a per-step `.jsonl` trace, and checks
that the replay reproduces the validation episode exactly (a reset-determinism
regression test).

## 100-episode result

| Metric | Value |
| --- | --- |
| Wins | **99 / 100** |
| Win rate (95% Wilson CI) | **99.0% (94.6%–99.8%)** |
| Point differential | **+4.36** per episode (4.99 for / 0.63 against) |
| Player paddle collisions | **0.14** / episode |
| Opponent paddle collisions | **12.84** / episode |
| Catches | **44.1** / episode |
| Suck held / push held | 268 / 228 steps per episode |
| Episode length | 452 steps |
| Truncated episodes | 0 |

If paddle collisions are near zero, the report distinguishes two cases: high
catch counts mean the agent is returning the ball with the suck/push mechanic,
while low catches mean it may be winning without returning the ball at all.
Use `--catch-threshold` and `--collision-threshold` to tune that verdict.

Seed-0 validation replay (the policy wins 5–1; the recorded replay matches the
validation episode exactly):

<img src="docs/episode_seed0.gif" alt="Saved PPO policy winning a validation episode on seed 0" width="288">

## Play live

Play against the saved model (you are the left paddle, the model is the right):

```powershell
uv run python scripts/play_live.py --mode human-vs-model
```

Watch the model play the built-in bot at 60 FPS:

```powershell
uv run python scripts/play_live.py --mode watch --episodes 3
```

The page keeps its own animation loop; Python only polls the state and sets the
model's paddle inputs at `--decision-hz` (default 15, matching `frame_skip=4`).
When the model plays the right paddle, the observation is horizontally
mirrored (`mirror_state`), so the same policy works without retraining.

Controls in `human-vs-model`: **arrow keys** — up/down move, right push, left
suck — or **W/S/D/A**. Arrows are layout-independent, so the mode works the
same on QWERTY and AZERTY keyboards. Click the game window first. `--episodes 0`
(the default) keeps playing until Ctrl+C.

## Tests

```powershell
uv run python -m pytest
uv run python scripts/smoke_env.py   # requires a browser
uv run python scripts/bench_env.py   # throughput + determinism
```

> On Windows, an application-control policy can block
> `.venv\Scripts\pytest.exe`. Running `uv run python -m pytest` avoids the
> blocked shim.
