"""Tests for the live-play helpers.

The script is loaded by path because ``scripts/`` is not a package.
"""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "play_live.py"


def load_play_live():
    spec = importlib.util.spec_from_file_location("play_live", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_score_counts_lost_lives_not_remaining_lives(make_state):
    play_live = load_play_live()

    # Left paddle has 5 lives left, the AI has 0 -> left won 5-0.
    raw = make_state(player_life=5, ai_life=0)
    assert play_live.score(raw) == (5, 0)

    # Left has 4, AI has 1 -> left won 4-1.
    raw = make_state(player_life=4, ai_life=1)
    assert play_live.score(raw) == (4, 1)

    # Both have 2 left -> 3-3.
    raw = make_state(player_life=2, ai_life=2)
    assert play_live.score(raw) == (3, 3)
