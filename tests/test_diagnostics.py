import csv

import numpy as np
import pytest

from aim_ac.diagnostics import (
    cosine,
    expected_update,
    run_exact_diagnostics,
    scaled_advantages,
    tabular_scores,
)


def test_aim_variants_preserve_preconditioned_expected_direction():
    probabilities = np.array([0.71, 0.21, 0.08])
    advantages = np.array([0.9, 0.3, -0.5])
    diagonal = np.array([0.2, 3.0, 1.4])
    reference = expected_update(probabilities, advantages, "reference", diagonal)
    for variant in ("aim_rms", "aim_max"):
        update = expected_update(probabilities, advantages, variant, diagonal)
        assert np.isclose(cosine(reference, update), 1.0)


def test_sample_normalizer_has_two_action_sign_reversal():
    probabilities = np.array([0.1, 0.9])
    advantages = np.array([2.0, 1.0])
    reference = expected_update(probabilities, advantages, "reference")
    intentional = expected_update(probabilities, advantages, "intentional")
    assert cosine(reference, intentional) < -0.999


def test_current_first_td_scale_matches_manual_bias_correction():
    td_errors = np.array([2.0, 0.25, -0.5])
    beta = 0.9
    prior_steps = 3
    prior_accumulator = 0.19

    actual = scaled_advantages(
        td_errors,
        prior_accumulator=prior_accumulator,
        prior_steps=prior_steps,
        beta=beta,
        statistic_order="current",
    )
    accumulator = beta * prior_accumulator + (1.0 - beta) * np.abs(td_errors)
    scale = accumulator / (1.0 - beta ** (prior_steps + 1))
    expected = np.clip(td_errors / (scale + 1e-8), -1.0, 1.0)

    assert np.allclose(actual, expected)
    assert actual[0] > 0.0 and actual[1] > 0.0 and actual[2] < 0.0
    zero = scaled_advantages(
        np.zeros(3),
        prior_accumulator=prior_accumulator,
        prior_steps=prior_steps,
        beta=beta,
        statistic_order="current",
    )
    assert np.array_equal(zero, np.zeros(3))


@pytest.mark.parametrize("variant", ["aim_rms", "aim_max"])
def test_current_order_uses_the_same_explicit_prior_history(variant):
    probabilities = np.array([0.78, 0.17, 0.05])
    advantages = np.array([1.0, 0.8, -0.2])
    beta = 0.999
    prior_steps = 10
    prior_second_moment = np.array([0.0029, 0.0017, 0.0008])
    original_history = prior_second_moment.copy()

    actual = expected_update(
        probabilities,
        advantages,
        variant,
        prior_second_moment=prior_second_moment,
        prior_steps=prior_steps,
        statistic_order="current",
        beta=beta,
    )

    scores = tabular_scores(probabilities)
    manual = np.zeros_like(probabilities)
    for action, score in enumerate(scores):
        current_moment = beta * prior_second_moment + (1.0 - beta) * score * score
        corrected = current_moment / (1.0 - beta ** (prior_steps + 1))
        diagonal = 1.0 / (np.sqrt(corrected) + 1e-8)
        gram = (scores * diagonal) @ scores.T
        if variant == "aim_rms":
            denominator = np.sqrt(np.sum(np.outer(probabilities, probabilities) * gram * gram)) + 1e-8
        else:
            denominator = np.max(np.abs(gram)) + 1e-8
        manual += probabilities[action] * advantages[action] * diagonal * score / denominator

    assert np.allclose(actual, manual)
    assert np.array_equal(prior_second_moment, original_history)

    lagged = expected_update(
        probabilities,
        advantages,
        variant,
        prior_second_moment=prior_second_moment,
        prior_steps=prior_steps,
        statistic_order="lagged",
        beta=beta,
    )
    assert not np.allclose(actual, lagged)


@pytest.mark.parametrize("variant", ["aim_rms", "aim_max"])
def test_preconditioner_order_cannot_affect_fixed_identity_diagonal(variant):
    probabilities = np.array([0.78, 0.17, 0.05])
    advantages = np.array([1.0, 0.8, -0.2])
    lagged = expected_update(probabilities, advantages, variant, statistic_order="lagged")
    current = expected_update(probabilities, advantages, variant, statistic_order="current")
    assert np.array_equal(lagged, current)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beta": 1.0},
        {"epsilon": 0.0},
        {"prior_steps": 1},
        {"prior_second_moment": np.array([0.1, 0.2]), "prior_steps": 0},
        {"prior_second_moment": np.array([np.nan, 0.2]), "prior_steps": 1},
    ],
)
def test_expected_update_rejects_incoherent_history(kwargs):
    with pytest.raises(ValueError):
        expected_update(np.array([0.4, 0.6]), np.array([1.0, -0.5]), "aim_rms", **kwargs)


def test_exact_csv_has_explicit_factorial_and_defined_denominators(tmp_path):
    summary = run_exact_diagnostics(tmp_path)
    with (tmp_path / "exact_diagnostics.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 63_486
    assert summary["csv_rows"] == len(rows)
    assert summary["two_action_unique_state_settings"] == 1_552
    assert summary["two_action_scale_expanded_configurations"] == 4_656
    assert summary["two_action_defined_unique_state_settings"] == 776
    assert summary["two_action_defined_scale_expanded_configurations"] == 2_328
    assert summary["two_action_degenerate_unique_state_settings"] == 776
    assert summary["two_action_degenerate_scale_expanded_configurations"] == 2_328
    assert summary["sampled_sign_reversal_unique_contexts"] == 170
    assert summary["sampled_sign_reversals_scale_expanded"] == 510
    assert np.isclose(summary["sampled_sign_reversal_rate_defined_unique"], 170 / 776)
    assert np.isclose(summary["sampled_sign_reversal_rate_all_unique"], 170 / 1_552)
    assert np.isclose(summary["sampled_sign_reversal_rate_defined_scale_expanded"], 510 / 2_328)
    assert np.isclose(summary["sampled_sign_reversal_rate_all_scale_expanded"], 510 / 4_656)
    assert summary["three_action_sampled_min_cosine"] < 0.0
    for normalizer in ("rms", "max"):
        lagged_key = f"three_action_{normalizer}_lagged_preconditioner_lagged_order_min_cosine"
        current_key = f"three_action_{normalizer}_lagged_preconditioner_current_order_min_cosine"
        assert np.isclose(summary[lagged_key], 1.0)
        assert summary[current_key] < 0.0

    factor_rows = [row for row in rows if row["normalizer"] in {"rms", "max"}]
    combinations = {
        (row["normalizer"], row["preconditioner"], row["statistic_order"])
        for row in factor_rows
    }
    assert combinations == {
        (normalizer, preconditioner, order)
        for normalizer in ("rms", "max")
        for preconditioner in ("identity", "lagged")
        for order in ("lagged", "current")
    }
    assert {float(row["intended_scale"]) for row in rows} == {0.001, 0.01, 0.1}
    assert {row["positive_scale_invariant"] for row in rows} == {"True"}
    assert all(
        row["statistic_order_applicable"] == ("False" if row["normalizer"] == "sampled" else "True")
        for row in rows
    )
    assert {row["td_scale_history_profile"] for row in rows} == {"previous_abs_td_1"}
    assert {int(row["td_scale_history_steps"]) for row in rows} == {1}
    assert np.allclose([float(row["prior_td_scale_accumulator"]) for row in rows], 0.001)

    identity_current = [
        row
        for row in factor_rows
        if row["preconditioner"] == "identity"
        and row["statistic_order"] == "current"
        and row["cosine_defined"] == "True"
    ]
    assert identity_current
    assert any(not np.isclose(float(row["cosine"]), 1.0) for row in identity_current)
    assert {row["current_first_components"] for row in identity_current} == {"td_scale"}

    paired_histories: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in factor_rows:
        if row["preconditioner"] != "lagged":
            continue
        key = (
            row["suite"],
            row["context_id"],
            row["intended_scale"],
            row["normalizer"],
            row["history_profile"],
        )
        paired_histories.setdefault(key, []).append(row)
    assert paired_histories
    assert all({row["statistic_order"] for row in pair} == {"lagged", "current"} for pair in paired_histories.values())
    assert all(len({row["prior_second_moment"] for row in pair}) == 1 for pair in paired_histories.values())

    degenerate = [row for row in rows if row["reference_defined"] == "False"]
    assert degenerate
    assert all(row["cosine_defined"] == "False" and row["cosine"] == "" for row in degenerate)
    assert all(
        row["sign_comparison_defined"] == "False" and row["sign_reversal"] == ""
        for row in degenerate
    )

    exact_direction_rows = [
        row
        for row in factor_rows
        if row["cosine_defined"] == "True"
        and row["statistic_order"] == "lagged"
    ]
    assert exact_direction_rows
    assert all(np.isclose(float(row["cosine"]), 1.0) for row in exact_direction_rows)
