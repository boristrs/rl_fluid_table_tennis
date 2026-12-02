"""Play against the trained PPO model, or watch it play the built-in bot.

Two modes:

``human-vs-model``
    You control the left paddle with the arrow keys (or W/S/D/A) and the saved
    policy controls the right paddle. Arrow keys are used because they are in
    the same place on QWERTY and AZERTY keyboards. The policy was trained on the
    left paddle, so its observation is horizontally mirrored (see
    :func:`RL_mod.state.mirror_state`).

``watch``
    The saved policy controls the left paddle and the game's built-in AI
    controls the right paddle, so you can watch the inference at 60 FPS.

Unlike the training environment, the page keeps its own 60 FPS animation loop.
Python only polls the state and sets the model's paddle inputs at
``--decision-hz`` (default 15 Hz, matching ``frame_skip=4`` during training).

Examples:
    uv run python scripts/play_live.py --mode human-vs-model
    uv run python scripts/play_live.py --mode watch --episodes 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from RL_mod.gym_env import PlasmaPongEnv  # noqa: E402
from RL_mod.state import encode_state, mirror_state  # noqa: E402

STARTING_LIVES = 5


def decide(model: PPO, raw: dict, mirrored: bool) -> np.ndarray:
    """Run one policy inference from the left- or right-paddle perspective."""
    observation = encode_state(mirror_state(raw) if mirrored else raw)
    action, _ = model.predict(observation, deterministic=True)
    return np.asarray(action).reshape(-1)


def score(raw: dict) -> tuple[int, int]:
    """Points scored by the left and right paddles.

    ``player.life``/``ai.life`` are *remaining* lives, so the left paddle's
    points are the lives the right paddle has lost, and vice versa.
    """
    return (
        STARTING_LIVES - int(raw["ai"]["life"]),
        STARTING_LIVES - int(raw["player"]["life"]),
    )


def play_episode(
    env: PlasmaPongEnv,
    model: PPO,
    mode: str,
    decision_hz: float,
) -> tuple[int, int]:
    """Play one game until a paddle runs out of lives, returning the score."""
    env.reset(seed=None)
    if mode == "human-vs-model":
        env.set_ai_control(True)
    else:
        env.set_player_control(True)

    mirrored = mode == "human-vs-model"
    period = 1.0 / decision_hz
    deadline = time.perf_counter()
    raw = env.observe()

    while int(raw["player"]["life"]) > 0 and int(raw["ai"]["life"]) > 0:
        action = decide(model, raw, mirrored)
        if mirrored:
            env.set_ai_action(action)
        else:
            env.set_player_action(action)

        deadline += period
        delay = deadline - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            # We fell behind (slow frame); do not try to catch up in a burst.
            deadline = time.perf_counter()

        raw = env.observe()

    return score(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["human-vs-model", "watch"],
        default="human-vs-model",
        help="human-vs-model: you play the model; watch: model plays the bot",
    )
    parser.add_argument("--model", default="ppo_plasma_pong_state")
    parser.add_argument("--episodes", type=int, default=0, help="0 = until Ctrl+C")
    parser.add_argument(
        "--decision-hz",
        type=float,
        default=15.0,
        help="model decisions per second (15 matches frame_skip=4 at 60 FPS)",
    )
    parser.add_argument("--pause", type=float, default=2.5, help="seconds between games")
    parser.add_argument("--browser", default="auto", choices=["auto", "chrome", "edge"])
    args = parser.parse_args()

    if args.decision_hz <= 0:
        raise SystemExit("--decision-hz must be positive")

    model_path = Path(args.model)
    if not model_path.exists() and not model_path.with_suffix(".zip").exists():
        raise SystemExit(f"Model not found: {args.model}")

    model = PPO.load(args.model)
    env = PlasmaPongEnv(
        observation_mode="state",
        render_mode="human",
        headless=False,
        manual=False,
        browser=args.browser,
    )

    if args.mode == "human-vs-model":
        print("You are the left paddle. The model is the right paddle.")
        print("Keys: arrows (up/down move, right push, left suck), or W/S/D/A.")
        print("Click the game window to focus it.")
    else:
        print("The model is the left paddle. The built-in bot is the right paddle.")
    print(f"Model decisions: {args.decision_hz:g} Hz, game: 60 FPS. Ctrl+C to quit.\n")

    episode = 0
    try:
        while args.episodes == 0 or episode < args.episodes:
            left, right = play_episode(env, model, args.mode, args.decision_hz)

            if args.mode == "human-vs-model":
                left_name, right_name = "YOU", "MODEL"
            else:
                left_name, right_name = "MODEL", "BOT"
            winner = left_name if left > right else right_name if right > left else "NOBODY"
            print(f"Game {episode + 1}: {left_name} {left} - {right} {right_name} ({winner} wins)")

            episode += 1
            if args.episodes == 0 or episode < args.episodes:
                time.sleep(args.pause)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
