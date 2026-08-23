import numpy as np

from aim_ac.network import CategoricalPolicy, MLP, RunningStandardizer, log_softmax


def test_log_softmax_preserves_extreme_log_probabilities_without_flooring():
    logits = np.array([10_000.0, 0.0, -10_000.0])
    actual = log_softmax(logits)
    assert np.all(np.isfinite(actual))
    assert np.allclose(actual, [0.0, -10_000.0, -20_000.0])
    assert actual[2] < np.log(1e-300)


def test_policy_scores_match_finite_differences():
    rng = np.random.default_rng(7)
    network = MLP.initialize(4, 5, 3, rng, 0.2)
    policy = CategoricalPolicy(network)
    observation = np.array([0.4, -1.2, 0.7, 2.0])
    _, scores = policy.all_scores(observation)
    epsilon = 1e-6
    indices = rng.choice(network.size, size=20, replace=False)
    for action in range(3):
        for index in indices:
            original = network.params[index]
            network.params[index] = original + epsilon
            plus = np.log(policy.probabilities(observation)[action])
            network.params[index] = original - epsilon
            minus = np.log(policy.probabilities(observation)[action])
            network.params[index] = original
            assert np.isclose(scores[action, index], (plus - minus) / (2 * epsilon), rtol=2e-5, atol=2e-6)


def test_scores_have_zero_policy_weighted_expectation():
    rng = np.random.default_rng(3)
    policy = CategoricalPolicy(MLP.initialize(2, 4, 3, rng, 0.1))
    probabilities, scores = policy.all_scores(np.array([1.0, -0.5]))
    assert np.allclose(probabilities @ scores, 0.0, atol=1e-12)


def test_running_standardizer_uses_only_past_observations():
    standardizer = RunningStandardizer.create(1)
    assert standardizer.transform(np.array([2.0]))[0] == 2.0
    standardizer.observe(np.array([2.0]))
    assert standardizer.transform(np.array([4.0]))[0] == 4.0
    standardizer.observe(np.array([4.0]))
    assert np.isclose(standardizer.transform(np.array([3.0]))[0], 0.0)
