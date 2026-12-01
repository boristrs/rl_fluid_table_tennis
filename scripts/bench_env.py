"""Measure throughput and verify that stepping is deterministic.

Run with:  uv run python scripts/bench_env.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from RL_mod.gym_env import PlasmaPongEnv  # noqa: E402

STEPS = 500


def rollout(env, actions):
    env.reset(seed=42)
    return [env.step(action)[0] for action in actions]


def main() -> None:
    env = PlasmaPongEnv(observation_mode="state", headless=True, max_steps=100_000)
    try:
        rng = np.random.default_rng(0)
        actions = [rng.integers(0, [3, 2, 2]) for _ in range(STEPS)]

        # Warm up the browser/JS engine.
        env.reset(seed=42)
        for action in actions[:20]:
            env.step(action)

        env.reset(seed=42)
        start = time.perf_counter()
        for action in actions:
            env.step(action)
        elapsed = time.perf_counter() - start
        print(
            f"{STEPS / elapsed:.1f} steps/s "
            f"({elapsed / STEPS * 1000:.2f} ms/step, frame_skip={env.frame_skip})"
        )

        first = rollout(env, actions)
        second = rollout(env, actions)
        differences = [
            index
            for index, (a, b) in enumerate(zip(first, second, strict=False))
            if not np.array_equal(a, b)
        ]
        print(f"deterministic: {not differences}")
        if differences:
            index = differences[0]
            print(f"first difference at step {index}:")
            print("  run 1:", first[index])
            print("  run 2:", second[index])
    finally:
        env.close()


if __name__ == "__main__":
    main()
