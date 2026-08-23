import numpy as np
import pytest

from aim_ac.algorithm import AgentConfig, LaggedDiagonalPreconditioner, StreamingActorCritic


def make_agent(method="aim_max", **changes):
    values = dict(method=method, observation_dim=2, action_dim=3, seed=9, actor_step=1e-4, critic_step=1e-3)
    values.update(changes)
    return StreamingActorCritic(AgentConfig(**values))


def test_lagged_preconditioner_rule_and_identity_initialization():
    preconditioner = LaggedDiagonalPreconditioner.create(2, beta=0.9, epsilon=1e-8)
    assert np.array_equal(preconditioner.current(), np.ones(2))
    preconditioner.update(np.array([2.0, 4.0]))
    assert np.allclose(preconditioner.second_moment, [0.4, 1.6])
    assert np.allclose(preconditioner.current(), [0.5, 0.25], atol=1e-8)


def test_aim_max_first_order_bound_holds_adversarially():
    rng = np.random.default_rng(81)
    for seed in range(25):
        agent = make_agent(seed=seed)
        agent.policy.network.params *= 10 ** rng.uniform(-2, 2)
        observation = rng.normal(size=2) * 10 ** rng.uniform(-3, 3)
        next_observation = rng.normal(size=2)
        for action in range(3):
            diagnostics = agent.update(observation, action, rng.normal() * 100, next_observation, False)
            assert not diagnostics.first_order_bound_violation
            assert diagnostics.first_order_max_abs_delta_log_probability <= (
                agent.config.actor_step * abs(diagnostics.scaled_advantage) + 1e-9
            )


def test_aim_max_realized_log_probability_change_converges_to_first_order_prediction():
    observation = np.array([0.4, -0.7])
    next_observation = np.array([-0.2, 0.1])
    action = 2
    reward = 0.6
    errors = []

    for actor_step in (1e-3, 1e-4, 1e-5):
        agent = make_agent(actor_step=actor_step)
        normalized = agent.normalized(observation)
        old_logs = agent.policy.log_probabilities(normalized)
        probabilities, scores = agent.policy.all_scores(normalized)
        sampled_score = scores[action]
        gram = scores @ scores.T
        normalizer = np.max(np.abs(gram)) + agent.config.epsilon
        td_error = reward - agent.critic.value(normalized)
        advantage = np.clip(
            td_error / (1.0 + agent.config.epsilon),
            -agent.config.advantage_clip,
            agent.config.advantage_clip,
        )
        actor_update = actor_step * advantage * sampled_score / normalizer
        predicted = scores @ actor_update

        diagnostics = agent.update(observation, action, reward, next_observation, True)
        realized = agent.policy.log_probabilities(normalized) - old_logs
        errors.append(np.max(np.abs(realized - predicted)))

        assert diagnostics.first_order_max_abs_delta_log_probability == pytest.approx(
            np.max(np.abs(predicted))
        )
        assert np.max(np.abs(predicted)) <= actor_step * abs(advantage) + 1e-12
        assert np.isclose(probabilities.sum(), 1.0)

    assert errors[1] < 0.02 * errors[0]
    assert errors[2] < 0.02 * errors[1]
    assert diagnostics.max_abs_delta_log_probability <= 1e-5 * abs(advantage) + 2e-10


@pytest.mark.parametrize("method", ["fixed", "intentional", "aim_rms", "aim_max"])
def test_every_transition_causes_exactly_one_actor_and_critic_update(method):
    agent = make_agent(method=method)
    rng = np.random.default_rng(5)
    for transition in range(31):
        agent.update(rng.normal(size=2), transition % 3, float(rng.normal()), rng.normal(size=2), transition % 7 == 0)
    agent.audit()
    assert agent.transitions_consumed == 31


def test_current_first_order_advances_td_scale_before_identity_preconditioned_update():
    lagged = make_agent(preconditioner="identity", statistic_order="lagged")
    current = make_agent(preconditioner="identity", statistic_order="current")
    current.policy.network.params[:] = lagged.policy.network.params
    current.critic.network.params[:] = lagged.critic.network.params
    lagged.critic.network.params[:] = 0.0
    current.critic.network.params[:] = 0.0
    transition = (np.zeros(2), 1, 0.25, np.zeros(2), True)

    lagged_diagnostics = lagged.update(*transition)
    current_diagnostics = current.update(*transition)

    assert lagged_diagnostics.scaled_advantage == pytest.approx(0.25, rel=1e-7)
    assert current_diagnostics.scaled_advantage == pytest.approx(1.0, rel=1e-7)
    assert lagged.td_scale.steps == current.td_scale.steps == 1
    assert lagged.td_scale.current() == pytest.approx(0.25)
    assert current.td_scale.current() == pytest.approx(0.25)
    assert not np.allclose(lagged.policy.network.params, current.policy.network.params)


def test_current_first_advances_scale_and_preconditioner_exactly_once():
    agent = make_agent(statistic_order="current")
    transition = (np.array([0.2, -0.7]), 1, 1.0, np.array([0.4, -0.2]), False)
    agent.update(*transition)

    assert agent.td_scale.steps == 1
    assert agent.actor_preconditioner.steps == 1


def test_lagged_and_current_first_orders_end_with_the_same_statistic_histories():
    lagged = make_agent(actor_step=0.0, critic_step=0.0, statistic_order="lagged")
    current = make_agent(actor_step=0.0, critic_step=0.0, statistic_order="current")
    current.policy.network.params[:] = lagged.policy.network.params
    current.critic.network.params[:] = lagged.critic.network.params
    transitions = [
        (np.array([0.2, -0.7]), 1, 1.0, np.array([0.4, -0.2]), False),
        (np.array([-0.1, 0.3]), 2, -0.4, np.array([0.8, 0.5]), True),
        (np.array([0.6, -0.2]), 0, 0.2, np.array([-0.3, 0.9]), False),
    ]

    lagged_advantages = []
    current_advantages = []
    for transition in transitions:
        lagged_advantages.append(lagged.update(*transition).scaled_advantage)
        current_advantages.append(current.update(*transition).scaled_advantage)

    assert lagged_advantages != current_advantages
    assert lagged.td_scale.steps == current.td_scale.steps == len(transitions)
    assert lagged.actor_preconditioner.steps == current.actor_preconditioner.steps == len(transitions)
    assert lagged.td_scale.value == pytest.approx(current.td_scale.value)
    assert np.allclose(
        lagged.actor_preconditioner.second_moment,
        current.actor_preconditioner.second_moment,
    )


def test_lagged_preconditioner_uses_identity_on_first_update_but_current_order_does_not():
    correct = make_agent(statistic_order="lagged")
    incorrect = make_agent(statistic_order="current")
    incorrect.policy.network.params[:] = correct.policy.network.params
    correct.critic.network.params[:] = 0.0
    incorrect.critic.network.params[:] = 0.0
    transition = (np.array([0.2, -0.7]), 1, 1.0, np.array([0.4, -0.2]), True)
    correct_diagnostics = correct.update(*transition)
    incorrect_diagnostics = incorrect.update(*transition)
    assert correct_diagnostics.scaled_advantage == pytest.approx(
        incorrect_diagnostics.scaled_advantage
    )
    assert not np.allclose(correct.policy.network.params, incorrect.policy.network.params)


def test_invalid_nan_update_is_rejected():
    agent = make_agent()
    update = np.zeros_like(agent.policy.network.params)
    update[0] = np.nan
    with pytest.raises(ValueError):
        agent.policy.network.add_(update)


def test_policy_change_diagnostics_are_not_capped_by_probability_floor():
    agent = make_agent(method="fixed", actor_step=1_500.0)
    agent.policy.network.params[-3:] = [1_000.0, -1_000.0, 0.0]
    observation = np.zeros(2)
    old_logs = agent.policy.log_probabilities(observation)

    diagnostics = agent.update(observation, 1, 1.0, observation, True)
    new_logs = agent.policy.log_probabilities(observation)

    exact_changes = new_logs - old_logs
    assert np.all(np.isfinite(exact_changes))
    assert diagnostics.max_abs_delta_log_probability == pytest.approx(np.max(np.abs(exact_changes)))
    assert diagnostics.local_kl == pytest.approx(-exact_changes[0])
    assert diagnostics.max_abs_delta_log_probability > 100.0
    assert diagnostics.local_kl > 100.0


def test_state_records_every_behavior_affecting_agent_setting():
    agent = make_agent(
        beta_scale=0.8,
        beta_preconditioner=0.7,
        epsilon=2e-7,
        advantage_clip=0.6,
        critic_update_norm_cap=0.4,
        observation_clip=3.0,
        observation_epsilon=4e-7,
        hidden_gain=1.2,
        policy_output_gain=0.02,
        critic_output_gain=0.9,
    )
    config = agent.state_dict()["config"]
    assert config == {
        "method": "aim_max",
        "observation_dim": 2,
        "action_dim": 3,
        "seed": 9,
        "hidden_dim": 32,
        "gamma": 0.99,
        "actor_step": 0.0001,
        "critic_step": 0.001,
        "beta_scale": 0.8,
        "beta_preconditioner": 0.7,
        "epsilon": 2e-7,
        "advantage_clip": 0.6,
        "critic_update_norm_cap": 0.4,
        "observation_clip": 3.0,
        "observation_epsilon": 4e-7,
        "hidden_gain": 1.2,
        "policy_output_gain": 0.02,
        "critic_output_gain": 0.9,
        "preconditioner": "lagged",
        "statistic_order": "lagged",
    }


def test_critic_uses_configured_advantage_clip_and_update_norm_cap():
    agent = make_agent(
        method="fixed",
        actor_step=0.0,
        critic_step=100.0,
        advantage_clip=0.25,
        critic_update_norm_cap=0.05,
    )
    before = agent.critic.network.params.copy()
    observation = np.zeros(2)

    diagnostics = agent.update(observation, 0, 100.0, observation, True)

    assert diagnostics.scaled_advantage == 0.25
    assert np.linalg.norm(agent.critic.network.params - before) == pytest.approx(0.05)


def test_invalid_normalization_and_cap_settings_are_rejected():
    with pytest.raises(ValueError, match="critic_update_norm_cap"):
        make_agent(critic_update_norm_cap=0.0)
    with pytest.raises(ValueError, match="beta_scale"):
        make_agent(beta_scale=1.0)
    with pytest.raises(ValueError, match="unknown preconditioner"):
        make_agent(preconditioner="typo")
    with pytest.raises(ValueError, match="unknown statistic_order"):
        make_agent(statistic_order="typo")
    with pytest.raises(ValueError, match="actor_step"):
        make_agent(actor_step=float("nan"))
    with pytest.raises(ValueError, match="hidden_dim"):
        make_agent(hidden_dim=0)
    with pytest.raises(ValueError, match="gamma"):
        make_agent(gamma=1.01)
