"""Shared fixtures for the browser-free unit tests."""

import pytest


@pytest.fixture
def make_state():
    """Return a factory that builds a raw ``__rl.state()``-shaped dict."""

    def _make(
        *,
        ball_x=48.0,
        ball_y=48.0,
        ball_vx=1.0,
        ball_vy=0.0,
        player_y=40.0,
        player_height=16.0,
        player_life=5,
        player_suck=False,
        player_push=False,
        ai_x=94.72,
        ai_y=40.0,
        ai_vy=0.0,
        ai_life=5,
        ai_suck=False,
        ai_push=True,
        collisions=0,
        caught=False,
        caught2=False,
        fluid_x=0.0,
        fluid_y=0.0,
    ):
        return {
            "W": 96,
            "H": 96,
            "ball": {
                "x": ball_x,
                "y": ball_y,
                "vx": ball_vx,
                "vy": ball_vy,
                "radius": 2.0,
                "out": False,
            },
            "player": {
                "x": 0.0,
                "y": player_y,
                "vy": 0.0,
                "width": 1.28,
                "height": player_height,
                "life": player_life,
                "suck": player_suck,
                "push": player_push,
                "collisions": collisions,
            },
            "ai": {
                "x": ai_x,
                "y": ai_y,
                "vy": ai_vy,
                "width": 1.28,
                "height": 16.0,
                "life": ai_life,
                "suck": ai_suck,
                "push": ai_push,
                "multiplayer": False,
                "collisions": 0,
            },
            "fluid": {"x": fluid_x, "y": fluid_y},
            "suck_counter_1": 100,
            "suck_counter_2": 100,
            "ball_caught": caught,
            "ball_caught2": caught2,
            "display": True,
            "running": True,
        }

    return _make
