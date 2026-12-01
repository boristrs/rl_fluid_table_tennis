from RL_mod.reward import RewardConfig, compute_reward


def test_scoring_rewards_positive(make_state):
    prev = make_state(ai_life=5)
    cur = make_state(ai_life=4)

    assert compute_reward(prev, cur) > 0


def test_conceding_rewards_negative(make_state):
    prev = make_state(player_life=5)
    cur = make_state(player_life=4)

    assert compute_reward(prev, cur) < 0


def test_collision_is_rewarded(make_state):
    prev = make_state(collisions=0)
    cur = make_state(collisions=1)

    reward = compute_reward(prev, cur, RewardConfig(collision=0.05, shaping=0.0))
    assert reward == 0.05


def test_catching_the_ball_is_rewarded(make_state):
    prev = make_state(caught=False)
    cur = make_state(caught=True)

    reward = compute_reward(prev, cur, RewardConfig(catch=0.05, shaping=0.0))
    assert reward == 0.05


def test_identical_states_give_no_reward(make_state):
    state = make_state()

    assert compute_reward(state, state) == 0.0


def test_shaping_rewards_moving_towards_the_ball(make_state):
    # Ball at y=48; paddle center moves 40 -> 48 (towards the ball).
    prev = make_state(ball_y=48.0, player_y=32.0)
    cur = make_state(ball_y=48.0, player_y=40.0)

    assert compute_reward(prev, cur) > 0


def test_shaping_penalizes_moving_away_from_the_ball(make_state):
    prev = make_state(ball_y=48.0, player_y=40.0)
    cur = make_state(ball_y=48.0, player_y=32.0)

    assert compute_reward(prev, cur) < 0


def test_potential_shaping_telescopes(make_state):
    # For potential-based shaping, the *discounted* shaping sum equals
    # gamma^n * phi_n - phi_0.
    cfg = RewardConfig(shaping=1.0, gamma=0.99)
    states = [make_state(player_y=y) for y in (0.0, 16.0, 32.0, 40.0)]

    total = 0.0
    discount = 1.0
    for previous, current in zip(states, states[1:], strict=False):
        total += discount * compute_reward(previous, current, cfg)
        discount *= cfg.gamma

    def potential(raw):
        center = raw["player"]["y"] + raw["player"]["height"] / 2
        return -abs(raw["ball"]["y"] - center) / raw["H"]

    expected = cfg.gamma**3 * potential(states[-1]) - potential(states[0])
    assert abs(total - expected) < 1e-9
