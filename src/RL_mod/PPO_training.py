"""Train a PPO agent on the Plasma Pong environment.

The environment now steps the game deterministically (exact frames, no
sleeping), so these settings are about learning, not about the browser.
Hyperparameter tuning and evaluation callbacks are the next branch.
"""

import argparse

from stable_baselines3 import PPO

try:
    from .gym_env import PlasmaPongEnv
except ImportError:
    from gym_env import PlasmaPongEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--observation-mode", choices=["state", "pixels"], default="state")
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--show", action="store_true", help="Show the browser window")
    parser.add_argument("--model-out", default="ppo_plasma_pong_state")
    parser.add_argument("--tensorboard", default="runs/")
    args = parser.parse_args()

    env = PlasmaPongEnv(
        observation_mode=args.observation_mode,
        frame_skip=args.frame_skip,
        headless=not args.show,
        render_mode=None,
    )

    is_state = args.observation_mode == "state"
    model = PPO(
        "MlpPolicy" if is_state else "CnnPolicy",
        env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]) if is_state else None,
        tensorboard_log=args.tensorboard,
    )
    model.learn(total_timesteps=args.timesteps)
    model.save(args.model_out)
    env.close()


if __name__ == "__main__":
    main()
