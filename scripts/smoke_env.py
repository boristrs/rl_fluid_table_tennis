"""Smoke-test the deterministic environment against a live browser.

Run with:  uv run python scripts/smoke_env.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from RL_mod.gym_env import PlasmaPongEnv  # noqa: E402


def main() -> None:
    env = PlasmaPongEnv(observation_mode="state", headless=True, max_steps=300)
    try:
        observation, info = env.reset(seed=0)
        print("reset:", observation.shape, info)

        total = 0.0
        steps = 0
        while True:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total += reward
            steps += 1
            if terminated or truncated:
                break

        print(f"steps={steps} return={total:.3f} info={info}")
        print("observation:", observation)
    finally:
        env.close()


if __name__ == "__main__":
    main()
