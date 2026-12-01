"""Encoding of the raw game state exposed by ``src/js/rl_api.js``.

The game is not fully observable from ball/paddle positions alone: the fluid
velocity field continuously changes the ball's velocity (see ``fluid.js``), so
the fluid sampled at the ball is part of the observation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Velocity values are unbounded (the fluid keeps adding to them), so squash
# them with tanh instead of feeding raw magnitudes to the network.
VELOCITY_SCALE = 5.0
STATE_DIM = 28


def _tanh(value: float) -> float:
    """Squash a possibly large velocity into (-1, 1)."""
    return float(np.tanh(float(value) / VELOCITY_SCALE))


def encode_state(raw: dict[str, Any]) -> np.ndarray:
    """Convert the ``__rl.state()`` object into a normalized float vector.

    Every component lands in [-1, 1] so the observation space is a simple
    ``Box(-1, 1, shape=(STATE_DIM,))``.
    """
    width = float(raw["W"]) or 1.0
    height = float(raw["H"]) or 1.0
    ball = raw["ball"]
    player = raw["player"]
    ai = raw["ai"]
    fluid = raw["fluid"]

    player_center = float(player["y"]) + float(player["height"]) / 2.0
    ai_center = float(ai["y"]) + float(ai["height"]) / 2.0

    vector = np.array(
        [
            # Ball
            float(ball["x"]) / width,
            float(ball["y"]) / height,
            _tanh(ball["vx"]),
            _tanh(ball["vy"]),
            float(ball["radius"]) / width,
            # Player paddle (top edge and center)
            float(player["y"]) / height,
            player_center / height,
            _tanh(player["vy"]),
            float(player["height"]) / height,
            # Opponent paddle (top edge and center)
            float(ai["y"]) / height,
            ai_center / height,
            _tanh(ai["vy"]),
            float(ai["height"]) / height,
            # Fluid velocity sampled at the ball: the missing piece of the MDP
            _tanh(fluid["x"]),
            _tanh(fluid["y"]),
            # Relative geometry
            (float(ball["x"]) - float(player["x"])) / width,
            (float(ball["y"]) - player_center) / height,
            (float(ball["x"]) - float(ai["x"])) / width,
            (float(ball["y"]) - ai_center) / height,
            # Suck resource and current input state
            float(raw["suck_counter_1"]) / 100.0,
            float(raw["suck_counter_2"]) / 100.0,
            float(bool(player["suck"])),
            float(bool(player["push"])),
            float(bool(raw["ball_caught"])),
            # Score and phase
            float(player["life"]) / 5.0,
            float(ai["life"]) / 5.0,
            float(bool(raw["display"])),
            float(bool(ball["out"])),
        ],
        dtype=np.float32,
    )
    return np.clip(vector, -1.0, 1.0)
