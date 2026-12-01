import numpy as np
import pytest

from RL_mod.state import STATE_DIM, VELOCITY_SCALE, encode_state, mirror_state


def test_encode_state_shape_and_bounds(make_state):
    observation = encode_state(make_state())

    assert observation.shape == (STATE_DIM,)
    assert observation.dtype == np.float32
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)


def test_player_center_is_below_top_edge(make_state):
    # y is the top edge, so the center is y + height / 2.
    observation = encode_state(make_state(player_y=48.0, player_height=16.0))

    assert observation[5] == np.float32(48.0 / 96.0)  # top edge
    assert observation[6] == np.float32(56.0 / 96.0)  # center


def test_large_velocities_are_squashed(make_state):
    observation = encode_state(make_state(ball_vx=1_000.0, ball_vy=-1_000.0))

    assert observation[2] > 0.99
    assert observation[3] < -0.99
    assert np.all(np.isfinite(observation))


def test_fluid_velocity_is_part_of_the_observation(make_state):
    observation = encode_state(make_state(fluid_x=VELOCITY_SCALE, fluid_y=0.0))

    assert np.isclose(observation[13], np.tanh(1.0), atol=1e-6)
    assert observation[14] == 0.0


def test_out_of_bounds_ball_is_clipped(make_state):
    observation = encode_state(make_state(ball_x=-10.0, ball_y=200.0))

    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)


def test_mirror_state_swaps_paddles_and_flips_x(make_state):
    raw = make_state(
        ball_x=20.0,
        ball_vx=3.0,
        player_y=10.0,
        ai_y=70.0,
        ai_suck=True,
        ai_push=False,
        player_push=True,
    )

    mirrored = mirror_state(raw)

    assert mirrored["ball"]["x"] == pytest.approx(76.0)
    assert mirrored["ball"]["vx"] == pytest.approx(-3.0)
    assert mirrored["player"]["y"] == pytest.approx(70.0)  # was the AI
    assert mirrored["ai"]["y"] == pytest.approx(10.0)  # was the player
    assert mirrored["player"]["x"] == pytest.approx(0.0)
    assert mirrored["ai"]["x"] == pytest.approx(94.72)
    assert mirrored["player"]["suck"] is True
    assert mirrored["player"]["push"] is False
    assert mirrored["ai"]["push"] is True


def test_mirror_state_swaps_resources_and_catch_flags(make_state):
    raw = make_state(caught=True, caught2=False)
    raw["suck_counter_1"] = 80
    raw["suck_counter_2"] = 20

    mirrored = mirror_state(raw)

    assert mirrored["suck_counter_1"] == 20
    assert mirrored["suck_counter_2"] == 80
    assert mirrored["ball_caught"] is False  # the AI's catch is now ours
    assert mirrored["ball_caught2"] is True


def test_mirror_state_flips_only_horizontal_fluid(make_state):
    mirrored = mirror_state(make_state(fluid_x=2.5, fluid_y=-1.5))

    assert mirrored["fluid"]["x"] == pytest.approx(-2.5)
    assert mirrored["fluid"]["y"] == pytest.approx(-1.5)


def test_mirror_state_is_an_involution(make_state):
    raw = make_state(ball_x=20.0, ball_vx=3.0, player_y=10.0, ai_y=70.0, ai_vy=-0.5)

    twice = mirror_state(mirror_state(raw))

    assert twice["ball"]["x"] == pytest.approx(raw["ball"]["x"])
    assert twice["ball"]["vx"] == pytest.approx(raw["ball"]["vx"])
    assert twice["player"]["x"] == pytest.approx(raw["player"]["x"])
    assert twice["player"]["y"] == pytest.approx(raw["player"]["y"])
    assert twice["player"]["vy"] == pytest.approx(raw["player"]["vy"])
    assert twice["ai"]["x"] == pytest.approx(raw["ai"]["x"])
    assert twice["ai"]["y"] == pytest.approx(raw["ai"]["y"])


def test_mirrored_state_encodes_the_mirrored_geometry(make_state):
    raw = make_state(
        ball_vx=3.0,
        player_y=40.0,
        ai_y=70.0,
        fluid_x=2.5,
        ai_suck=True,
    )

    observation = encode_state(mirror_state(raw))

    assert observation.shape == (STATE_DIM,)
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)
    assert observation[2] == pytest.approx(np.tanh(-3.0 / VELOCITY_SCALE), abs=1e-6)
    assert observation[5] == pytest.approx(70.0 / 96.0, abs=1e-6)  # mirrored player
    assert observation[9] == pytest.approx(40.0 / 96.0, abs=1e-6)  # mirrored opponent
    assert observation[13] == pytest.approx(np.tanh(-2.5 / VELOCITY_SCALE), abs=1e-6)
    assert observation[21] == pytest.approx(1.0)  # AI suck is now our suck
