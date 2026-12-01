"""Reward function for the Plasma Pong environment.

Kept as a pure function of two consecutive raw states so it can be unit tested
without a browser.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights.

    The vertical-alignment term is potential-based (Ng et al., 1999), so it
    cannot change the optimal policy; it only densifies the learning signal.
    """

    score: float = 1.0
    concede: float = 1.0
    collision: float = 0.05
    catch: float = 0.05
    shaping: float = 0.02
    gamma: float = 0.99


def _alignment_potential(raw: dict[str, Any]) -> float:
    """Negative distance between the ball and the player paddle center."""
    height = float(raw["H"]) or 1.0
    ball = raw["ball"]
    player = raw["player"]
    center = float(player["y"]) + float(player["height"]) / 2.0
    return -abs(float(ball["y"]) - center) / height


def compute_reward(
    prev: dict[str, Any],
    cur: dict[str, Any],
    config: RewardConfig | None = None,
) -> float:
    """Reward for the transition ``prev -> cur``."""
    cfg = config or RewardConfig()
    reward = 0.0

    # Points.
    if int(cur["ai"]["life"]) < int(prev["ai"]["life"]):
        reward += cfg.score
    if int(cur["player"]["life"]) < int(prev["player"]["life"]):
        reward -= cfg.concede

    # Successful returns.
    collisions = int(cur["player"].get("collisions", 0)) - int(prev["player"].get("collisions", 0))
    if collisions > 0:
        reward += cfg.collision * collisions

    # Catching the ball with the suck mechanic.
    if cur.get("ball_caught") and not prev.get("ball_caught"):
        reward += cfg.catch

    # Potential-based shaping towards vertical alignment with the ball.
    if cfg.shaping:
        reward += cfg.shaping * (cfg.gamma * _alignment_potential(cur) - _alignment_potential(prev))

    return float(reward)
