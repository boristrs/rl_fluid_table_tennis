import numpy as np

from RL_mod.state import STATE_DIM, VELOCITY_SCALE, encode_state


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
