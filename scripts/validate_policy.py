"""Validate a trained PPO policy over many episodes.

Reports win rate with a 95% Wilson confidence interval, point differential,
and collisions. Replays the first winning episode and writes a GIF plus a
per-step JSONL trace so you can see *how* it wins.

Run:
    uv run python scripts/validate_policy.py --episodes 100
    uv run python scripts/validate_policy.py --episodes 100 --show
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from RL_mod.gym_env import PlasmaPongEnv  # noqa: E402
from RL_mod.validation import (  # noqa: E402
    EpisodeResult,
    format_summary,
    summarize,
)

STARTING_LIVES = 5


def run_episode(env, model, seed: int, deterministic: bool = True) -> EpisodeResult:
    """Run one episode and collect outcome plus behavioural counters."""
    observation, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    catches = 0
    suck_steps = 0
    push_steps = 0
    previous_caught = int(info.get("ball_caught", 0))
    terminated = truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=deterministic)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        caught = int(info.get("ball_caught", 0))
        if caught and not previous_caught:
            catches += 1
        previous_caught = caught
        suck_steps += int(info.get("player_suck", 0))
        push_steps += int(info.get("player_push", 0))

    player_life = int(info["player_life"])
    opponent_life = int(info["opponent_life"])
    return EpisodeResult(
        seed=seed,
        win=opponent_life <= 0 and player_life > 0,
        terminated=terminated,
        truncated=truncated,
        steps=steps,
        reward=total_reward,
        points_for=STARTING_LIVES - opponent_life,
        points_against=STARTING_LIVES - player_life,
        player_life=player_life,
        opponent_life=opponent_life,
        collisions=int(info["player_collisions"]),
        opponent_collisions=int(info.get("opponent_collisions", 0)),
        catches=catches,
        suck_steps=suck_steps,
        push_steps=push_steps,
    )


def record_episode(
    env: PlasmaPongEnv,
    model,
    seed: int,
    out_dir: Path,
    frame_skip: int,
    gif_fps: float | None = None,
) -> dict:
    """Replay one episode deterministically, saving a GIF and a JSONL trace."""
    env.draw_hud = True
    observation, info = env.reset(seed=seed)
    frames = []
    trace = []
    catches = 0
    previous_caught = int(info.get("ball_caught", 0))
    terminated = truncated = False
    step = 0

    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        frame = env.render()
        if frame is not None:
            frames.append(frame)

        caught = int(info.get("ball_caught", 0))
        if caught and not previous_caught:
            catches += 1
        previous_caught = caught

        raw = env.raw_state or {}
        trace.append(
            {
                "step": step,
                "action": [int(value) for value in np.asarray(action).reshape(-1)],
                "reward": float(reward),
                "life": {
                    "player": int(info["player_life"]),
                    "opponent": int(info["opponent_life"]),
                },
                "collisions": int(info["player_collisions"]),
                "ball_caught": bool(info.get("ball_caught", 0)),
                "suck_counter": int(info.get("suck_counter", 0)),
                "ball": raw.get("ball"),
                "player": raw.get("player"),
                "ai": raw.get("ai"),
                "fluid": raw.get("fluid"),
            }
        )
        step += 1
    env.draw_hud = False

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"episode_seed{seed}"
    gif_path = out_dir / f"{stem}.gif"
    trace_path = out_dir / f"{stem}.jsonl"

    duration_ms = 1000.0 * frame_skip / 60.0
    if gif_fps:
        duration_ms = 1000.0 / gif_fps
    images = [
        Image.fromarray(np.asarray(frame)).resize((288, 288), Image.NEAREST) for frame in frames
    ]
    if images:
        images[0].save(
            gif_path,
            save_all=True,
            append_images=images[1:],
            duration=int(duration_ms),
            loop=0,
        )
    with trace_path.open("w", encoding="utf-8") as handle:
        for row in trace:
            handle.write(json.dumps(row) + "\n")

    return {
        "gif": gif_path,
        "trace": trace_path,
        "player_life": int(info["player_life"]),
        "opponent_life": int(info["opponent_life"]),
        "steps": step,
        "catches": catches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ppo_plasma_pong_state")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--show", action="store_true", help="Show the browser window")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions")
    parser.add_argument("--collision-threshold", type=float, default=1.0)
    parser.add_argument("--catch-threshold", type=float, default=10.0)
    parser.add_argument("--record-dir", default="runs/validation")
    parser.add_argument("--record-seed", type=int, default=None)
    parser.add_argument("--gif-fps", type=float, default=None)
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists() and not model_path.with_suffix(".zip").exists():
        raise SystemExit(f"Model not found: {args.model}")

    env = PlasmaPongEnv(
        observation_mode="state",
        frame_skip=args.frame_skip,
        max_steps=args.max_steps,
        headless=not args.show,
        render_mode="rgb_array",
        draw_hud=False,
    )
    deterministic = not args.stochastic

    try:
        model = PPO.load(args.model, env=env)
        results = []
        first_win_seed = None

        for index in range(args.episodes):
            seed = args.seed_start + index
            result = run_episode(env, model, seed, deterministic=deterministic)
            results.append(result)
            if first_win_seed is None and result.win:
                first_win_seed = seed
            if args.verbose:
                print(
                    f"seed={seed:4d} win={result.win!s:5s} "
                    f"{result.points_for}-{result.points_against} "
                    f"collisions={result.collisions} steps={result.steps}"
                )

        summary = summarize(results)
        print()
        print(format_summary(summary, args.collision_threshold, args.catch_threshold))

        record_seed = args.record_seed
        if record_seed is None:
            record_seed = first_win_seed

        if not args.no_record and record_seed is not None:
            if args.stochastic:
                print("\nNote: recorded replay uses deterministic actions.")
            record = record_episode(
                env,
                model,
                record_seed,
                Path(args.record_dir),
                args.frame_skip,
                args.gif_fps,
            )
            won = record["opponent_life"] <= 0 and record["player_life"] > 0
            print(
                f"\nRecorded seed {record_seed}: "
                f"{record['opponent_life']} opponent lives, "
                f"{record['player_life']} player lives, "
                f"{record['steps']} steps, {record['catches']} catches"
            )
            print(f"  {record['gif']}")
            print(f"  {record['trace']}")
            if not won:
                print(
                    "WARNING: deterministic replay of that seed did not win; "
                    "the recorded episode may not match the validation run."
                )
            expected = next((r for r in results if r.seed == record_seed), None)
            if expected is not None:
                expected_for = STARTING_LIVES - expected.opponent_life
                expected_against = STARTING_LIVES - expected.player_life
                replay_for = STARTING_LIVES - record["opponent_life"]
                replay_against = STARTING_LIVES - record["player_life"]
                matched = (replay_for, replay_against, record["steps"]) == (
                    expected_for,
                    expected_against,
                    expected.steps,
                )
                if matched:
                    print(
                        "Determinism OK: the recorded replay matches the "
                        "validation episode exactly."
                    )
                else:
                    print(
                        "WARNING: replay diverged from the validation run "
                        f"(validation {expected_for}-{expected_against} in "
                        f"{expected.steps} steps vs replay "
                        f"{replay_for}-{replay_against} in {record['steps']} steps)."
                    )
        elif not args.no_record:
            print("\nNo winning episode to record.")

        out_dir = Path(args.record_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": asdict(summary),
            "episodes": [{**asdict(result), "point_diff": result.point_diff} for result in results],
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Summary: {summary_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
