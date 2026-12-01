"""Aggregate statistics for policy validation.

Pure functions and dataclasses so they can be tested without a browser.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    win: bool
    terminated: bool
    truncated: bool
    steps: int
    reward: float
    points_for: int
    points_against: int
    player_life: int
    opponent_life: int
    collisions: int
    opponent_collisions: int
    catches: int
    suck_steps: int
    push_steps: int

    @property
    def point_diff(self) -> int:
        return self.points_for - self.points_against


@dataclass
class Summary:
    """Aggregate statistics over a set of episodes."""

    episodes: int
    wins: int
    win_rate: float
    ci_low: float
    ci_high: float
    mean_point_diff: float
    mean_points_for: float
    mean_points_against: float
    mean_collisions: float
    mean_opponent_collisions: float
    mean_catches: float
    mean_suck_steps: float
    mean_push_steps: float
    mean_steps: float
    mean_reward: float
    truncated: int


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion.

    Wilson is preferable to the normal approximation for small ``n`` and for
    proportions near 0 or 1 (e.g. 10/10 wins).
    """
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, center - half), min(1.0, center + half))


def summarize(results: list[EpisodeResult]) -> Summary:
    """Aggregate per-episode results into a :class:`Summary`."""
    n = len(results)
    if n == 0:
        return Summary(
            episodes=0,
            wins=0,
            win_rate=0.0,
            ci_low=0.0,
            ci_high=1.0,
            mean_point_diff=0.0,
            mean_points_for=0.0,
            mean_points_against=0.0,
            mean_collisions=0.0,
            mean_opponent_collisions=0.0,
            mean_catches=0.0,
            mean_suck_steps=0.0,
            mean_push_steps=0.0,
            mean_steps=0.0,
            mean_reward=0.0,
            truncated=0,
        )

    wins = sum(1 for result in results if result.win)
    ci_low, ci_high = wilson_interval(wins, n)
    return Summary(
        episodes=n,
        wins=wins,
        win_rate=wins / n,
        ci_low=ci_low,
        ci_high=ci_high,
        mean_point_diff=sum(r.point_diff for r in results) / n,
        mean_points_for=sum(r.points_for for r in results) / n,
        mean_points_against=sum(r.points_against for r in results) / n,
        mean_collisions=sum(r.collisions for r in results) / n,
        mean_opponent_collisions=sum(r.opponent_collisions for r in results) / n,
        mean_catches=sum(r.catches for r in results) / n,
        mean_suck_steps=sum(r.suck_steps for r in results) / n,
        mean_push_steps=sum(r.push_steps for r in results) / n,
        mean_steps=sum(r.steps for r in results) / n,
        mean_reward=sum(r.reward for r in results) / n,
        truncated=sum(1 for result in results if result.truncated),
    )


def format_summary(
    summary: Summary,
    collision_threshold: float = 1.0,
    catch_threshold: float = 10.0,
) -> str:
    """Render a human-readable validation report plus a collision verdict.

    Paddle collisions are one way to return the ball, but the suck mechanic is
    the other: the agent can catch the ball and fire it back without ever
    touching it with the paddle. A low collision count is therefore only
    suspicious when the agent is *also* not catching the ball; if catches are
    high, the low collision count is explained by the suck-based strategy.
    """
    lines = [
        f"Episodes: {summary.episodes}",
        (
            f"Win rate: {summary.win_rate:.1%} "
            f"(95% Wilson CI: {summary.ci_low:.1%}-{summary.ci_high:.1%})"
        ),
        (
            f"Point differential: {summary.mean_point_diff:+.2f} "
            f"({summary.mean_points_for:.2f} for / "
            f"{summary.mean_points_against:.2f} against)"
        ),
        f"Player-ball collisions per episode: {summary.mean_collisions:.2f}",
        f"Opponent-ball collisions per episode: {summary.mean_opponent_collisions:.2f}",
        (
            f"Catches per episode: {summary.mean_catches:.2f} "
            f"(suck held {summary.mean_suck_steps:.1f} steps, "
            f"push held {summary.mean_push_steps:.1f} steps)"
        ),
        f"Episode length: {summary.mean_steps:.1f} steps",
        f"Episode reward: {summary.mean_reward:+.3f}",
        f"Truncated episodes: {summary.truncated}",
    ]
    if summary.mean_collisions >= collision_threshold:
        lines.append(f"OK: collisions {summary.mean_collisions:.2f} >= {collision_threshold:.2f}.")
    elif summary.mean_catches >= catch_threshold:
        lines.append(
            f"NOTE: collisions {summary.mean_collisions:.2f} < "
            f"{collision_threshold:.2f}, but {summary.mean_catches:.2f} "
            "catches/episode: the agent is winning via suck-based returns "
            "(catching and firing the ball) rather than paddle hits. Confirm "
            "in the recorded trace/GIF that this is not a repeated exploit."
        )
    else:
        lines.append(
            f"WARNING: collisions {summary.mean_collisions:.2f} < "
            f"{collision_threshold:.2f} and only {summary.mean_catches:.2f} "
            "catches/episode; the agent may be winning without returning the "
            "ball. Inspect the recorded trace/GIF."
        )
    return "\n".join(lines)
