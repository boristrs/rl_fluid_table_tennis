import pytest

from RL_mod.validation import (
    EpisodeResult,
    format_summary,
    summarize,
    wilson_interval,
)


def make_result(**overrides):
    defaults = dict(
        seed=0,
        win=True,
        terminated=True,
        truncated=False,
        steps=100,
        reward=5.0,
        points_for=5,
        points_against=0,
        player_life=5,
        opponent_life=0,
        collisions=1,
        opponent_collisions=3,
        catches=2,
        suck_steps=10,
        push_steps=80,
    )
    defaults.update(overrides)
    return EpisodeResult(**defaults)


def test_wilson_interval_empty():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_interval_perfect_record():
    low, high = wilson_interval(10, 10)

    assert 0.70 < low < 0.75
    assert high == 1.0


def test_wilson_interval_half():
    low, high = wilson_interval(5, 10)

    assert 0.2 < low < 0.3
    assert 0.7 < high < 0.8


def test_summarize_aggregates():
    results = [
        make_result(),
        make_result(
            seed=1,
            win=False,
            points_for=4,
            points_against=5,
            opponent_life=1,
            player_life=0,
            collisions=0,
        ),
    ]

    summary = summarize(results)

    assert summary.episodes == 2
    assert summary.wins == 1
    assert summary.win_rate == 0.5
    assert summary.mean_point_diff == pytest.approx(2.0)
    assert summary.mean_collisions == pytest.approx(0.5)
    assert summary.mean_catches == pytest.approx(2.0)


def test_format_summary_warns_on_low_collisions_and_low_catches():
    summary = summarize([make_result(collisions=0, catches=0)])

    text = format_summary(summary, collision_threshold=1.0, catch_threshold=10.0)

    assert "WARNING" in text
    assert "without returning the ball" in text


def test_format_summary_explains_low_collisions_with_high_catches():
    summary = summarize([make_result(collisions=0, catches=60)])

    text = format_summary(summary, collision_threshold=1.0, catch_threshold=10.0)

    assert "NOTE" in text
    assert "suck-based returns" in text
    assert "WARNING" not in text
    assert "without returning the ball" not in text


def test_format_summary_ok_on_high_collisions():
    summary = summarize([make_result(collisions=5)])

    text = format_summary(summary, collision_threshold=1.0)

    assert "OK" in text
