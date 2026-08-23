"""Exact action-enumeration diagnostics for the proposed mechanism."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import numpy as np

# The grid's smallest substantive reference norm is orders of magnitude larger;
# this threshold treats only epsilon-induced residuals after equal clipping as
# the intended zero-reference cases.
Normalizer = Literal["reference", "intentional", "aim_rms", "aim_max"]
StatisticOrder = Literal["lagged", "current"]
REFERENCE_TOLERANCE = 1e-7


def tabular_scores(probabilities: np.ndarray) -> np.ndarray:
    """Return one categorical log-policy score per action and logit."""
    return np.eye(probabilities.size) - probabilities[None, :]


def _history_diagonal(
    second_moment: np.ndarray,
    steps: int,
    beta: float,
    epsilon: float,
) -> np.ndarray:
    """Return the bias-corrected RMS diagonal represented by a history."""
    if steps < 0:
        raise ValueError("prior_steps must be non-negative")
    if np.any(second_moment < 0.0):
        raise ValueError("prior_second_moment must be non-negative")
    if steps == 0:
        return np.ones_like(second_moment)
    corrected = second_moment / (1.0 - beta**steps)
    return 1.0 / (np.sqrt(corrected) + epsilon)


def _advance_history(
    second_moment: np.ndarray,
    steps: int,
    score: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, int]:
    return beta * second_moment + (1.0 - beta) * score * score, steps + 1


def scaled_advantages(
    td_errors: np.ndarray,
    *,
    prior_accumulator: float,
    prior_steps: int,
    beta: float = 0.999,
    statistic_order: StatisticOrder = "lagged",
    epsilon: float = 1e-8,
    clip: float = 1.0,
) -> np.ndarray:
    """Return branch-wise coefficients for lagged or current-first TD scaling.

    ``prior_accumulator`` stores the uncorrected exponential moving average of
    absolute TD errors. Every action branch starts from this same history. A
    current-first branch advances the history with its own ``abs(td_error)``
    before bias correction; a lagged branch reads the shared prior scale.
    """
    errors = np.asarray(td_errors, dtype=np.float64)
    if errors.ndim != 1 or not np.isfinite(errors).all():
        raise ValueError("td_errors must be a finite vector")
    if not np.isfinite(prior_accumulator) or prior_accumulator < 0.0:
        raise ValueError("prior_accumulator must be finite and non-negative")
    if prior_steps < 0:
        raise ValueError("prior_steps must be non-negative")
    if prior_steps == 0 and prior_accumulator != 0.0:
        raise ValueError("a zero-step scale history must have a zero accumulator")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must satisfy 0 <= beta < 1")
    if statistic_order not in {"lagged", "current"}:
        raise ValueError(f"unknown statistic order: {statistic_order}")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    if not np.isfinite(clip) or clip <= 0.0:
        raise ValueError("clip must be finite and positive")

    if statistic_order == "current":
        accumulator = beta * prior_accumulator + (1.0 - beta) * np.abs(errors)
        scale = accumulator / (1.0 - beta ** (prior_steps + 1))
    elif prior_steps == 0:
        scale = np.ones_like(errors)
    else:
        scale = np.full_like(errors, prior_accumulator / (1.0 - beta**prior_steps))
    return np.clip(errors / (scale + epsilon), -clip, clip)


def _normalizer(
    probabilities: np.ndarray,
    scores: np.ndarray,
    diagonal: np.ndarray,
    action: int,
    variant: Normalizer,
    epsilon: float,
) -> float:
    if variant == "reference":
        return 1.0
    gram = (scores * diagonal) @ scores.T
    if variant == "intentional":
        return float(gram[action, action] + epsilon)
    if variant == "aim_rms":
        weights = np.outer(probabilities, probabilities)
        return float(np.sqrt(np.sum(weights * gram * gram)) + epsilon)
    if variant == "aim_max":
        return float(np.max(np.abs(gram)) + epsilon)
    raise ValueError(f"unknown normalizer: {variant}")


def expected_update(
    probabilities: np.ndarray,
    advantages: np.ndarray,
    variant: Normalizer,
    diagonal: np.ndarray | None = None,
    beta: float = 0.999,
    *,
    prior_second_moment: np.ndarray | None = None,
    prior_steps: int = 0,
    statistic_order: StatisticOrder = "lagged",
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Enumerate the conditional expected actor update exactly.

    ``prior_second_moment`` and ``prior_steps`` describe one explicit history
    shared by every possible current action. With ``statistic_order="lagged"``,
    that history supplies a common preconditioner. With ``"current"``, each
    action branch first advances the *same* history with its own score. This
    isolates update order without changing the pre-update history.

    Omitting the history selects a fixed ``diagonal`` (identity by default).
    Statistic order then has no effect, as expected for the identity control.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    advantages = np.asarray(advantages, dtype=np.float64)
    if probabilities.ndim != 1 or advantages.shape != probabilities.shape:
        raise ValueError("probabilities and advantages must be equal-length vectors")
    if not np.isfinite(probabilities).all() or not np.isfinite(advantages).all():
        raise ValueError("probabilities and advantages must be finite")
    if np.any(probabilities < 0.0) or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("probabilities must be non-negative and sum to one")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must satisfy 0 <= beta < 1")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if statistic_order not in {"lagged", "current"}:
        raise ValueError(f"unknown statistic order: {statistic_order}")
    if diagonal is not None and prior_second_moment is not None:
        raise ValueError("pass either a fixed diagonal or a preconditioner history, not both")

    scores = tabular_scores(probabilities)
    fixed_diagonal = np.ones(probabilities.size) if diagonal is None else np.asarray(diagonal, dtype=np.float64)
    if (
        fixed_diagonal.shape != probabilities.shape
        or not np.isfinite(fixed_diagonal).all()
        or np.any(fixed_diagonal <= 0.0)
    ):
        raise ValueError("diagonal must be a positive vector matching probabilities")

    history: np.ndarray | None = None
    if prior_second_moment is not None:
        history = np.asarray(prior_second_moment, dtype=np.float64)
        if history.shape != probabilities.shape:
            raise ValueError("prior_second_moment must match probabilities")
        if not np.isfinite(history).all():
            raise ValueError("prior_second_moment must be finite")
        if prior_steps == 0 and np.any(history != 0.0):
            raise ValueError("a zero-step history must have a zero second moment")
        lagged_diagonal = _history_diagonal(history, prior_steps, beta, epsilon)
    else:
        if prior_steps != 0:
            raise ValueError("prior_steps requires prior_second_moment")
        lagged_diagonal = fixed_diagonal

    update = np.zeros_like(probabilities)
    for action, score in enumerate(scores):
        action_diagonal = lagged_diagonal
        if history is not None and statistic_order == "current":
            current_moment, current_steps = _advance_history(history, prior_steps, score, beta)
            action_diagonal = _history_diagonal(current_moment, current_steps, beta, epsilon)
        denominator = _normalizer(
            probabilities,
            scores,
            action_diagonal,
            action,
            variant,
            epsilon,
        )
        update += probabilities[action] * advantages[action] * action_diagonal * score / denominator
    return update


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.dot(first, second) / denominator) if denominator > 1e-14 else float("nan")


def _one_step_histories(scores: np.ndarray, beta: float) -> list[tuple[np.ndarray, str]]:
    """Enumerate every possible one-gradient history, nu_1=(1-beta)g_1^2."""
    return [
        ((1.0 - beta) * score * score, f"previous_action_{action}")
        for action, score in enumerate(scores)
    ]


def _diagnostic_row(
    *,
    suite: str,
    context_id: str,
    probabilities: np.ndarray,
    rewards: np.ndarray,
    reward_ratio: float | str,
    critic_offset: float,
    intended_scale: float,
    normalizer: Literal["sampled", "rms", "max"],
    preconditioner: Literal["identity", "lagged"],
    statistic_order: StatisticOrder,
    prior_second_moment: np.ndarray | None,
    prior_steps: int,
    history_profile: str,
    beta: float,
) -> dict[str, float | int | str | bool]:
    td_errors = rewards - critic_offset
    scale_beta = beta
    scale_history_steps = 1
    prior_scale_accumulator = 1.0 - scale_beta
    reference_advantages = scaled_advantages(
        td_errors,
        prior_accumulator=prior_scale_accumulator,
        prior_steps=scale_history_steps,
        beta=scale_beta,
        statistic_order="lagged",
    )
    update_advantages = scaled_advantages(
        td_errors,
        prior_accumulator=prior_scale_accumulator,
        prior_steps=scale_history_steps,
        beta=scale_beta,
        statistic_order=statistic_order,
    )
    variant: Normalizer = {
        "sampled": "intentional",
        "rms": "aim_rms",
        "max": "aim_max",
    }[normalizer]
    reference = expected_update(
        probabilities,
        reference_advantages,
        "reference",
        prior_second_moment=prior_second_moment,
        prior_steps=prior_steps,
        statistic_order="lagged",
        beta=beta,
    )
    update = intended_scale * expected_update(
        probabilities,
        update_advantages,
        variant,
        prior_second_moment=prior_second_moment,
        prior_steps=prior_steps,
        statistic_order=statistic_order,
        beta=beta,
    )

    reference_norm = float(np.linalg.norm(reference))
    update_norm = float(np.linalg.norm(update))
    reference_defined = bool(reference_norm > REFERENCE_TOLERANCE)
    cosine_defined = bool(reference_defined and update_norm > 1e-14)
    cosine_value = float(np.dot(reference, update) / (reference_norm * update_norm)) if cosine_defined else ""
    reference_difference = float(reference[0] - reference[1])
    update_difference = float(update[0] - update[1])
    sign_defined = bool(suite == "two_action" and abs(reference_difference) > REFERENCE_TOLERANCE)
    sign_reversal = bool(reference_difference * update_difference < 0.0) if sign_defined else ""
    return {
        "suite": suite,
        "context_id": context_id,
        "configuration_id": (
            f"{context_id}_eta_{intended_scale:g}_{normalizer}_{preconditioner}_"
            f"{statistic_order}_{history_profile}"
        ),
        "probability_vector": ";".join(f"{value:.12g}" for value in probabilities),
        "reward_vector": ";".join(f"{value:.12g}" for value in rewards),
        "td_error_vector": ";".join(f"{value:.12g}" for value in td_errors),
        "reference_advantage_vector": ";".join(f"{value:.12g}" for value in reference_advantages),
        "update_advantage_vector": ";".join(f"{value:.12g}" for value in update_advantages),
        "p_action_1": float(probabilities[0]),
        "reward_ratio": reward_ratio,
        "critic_offset": critic_offset,
        "intended_scale": intended_scale,
        "positive_scale_invariant": True,
        "normalizer": normalizer,
        "preconditioner": preconditioner,
        "statistic_order": statistic_order,
        "statistic_order_applicable": normalizer != "sampled",
        "current_first_components": (
            "none"
            if statistic_order == "lagged"
            else "td_scale_and_preconditioner"
            if preconditioner == "lagged"
            else "td_scale"
        ),
        "td_scale_history_profile": "previous_abs_td_1",
        "td_scale_history_steps": scale_history_steps,
        "td_scale_beta": scale_beta,
        "prior_td_scale_accumulator": prior_scale_accumulator,
        "history_profile": history_profile,
        "history_steps": prior_steps,
        "preconditioner_beta": beta,
        "prior_second_moment": (
            "" if prior_second_moment is None else ";".join(f"{value:.17g}" for value in prior_second_moment)
        ),
        "reference_norm": reference_norm,
        "update_norm": update_norm,
        "reference_defined": reference_defined,
        "cosine_defined": cosine_defined,
        "cosine": cosine_value,
        "reference_logit_difference": reference_difference,
        "update_logit_difference": update_difference,
        "sign_comparison_defined": sign_defined,
        "sign_reversal": sign_reversal,
    }


def _factorial_rows(
    *,
    suite: str,
    context_id: str,
    probabilities: np.ndarray,
    rewards: np.ndarray,
    reward_ratio: float | str,
    critic_offset: float,
    intended_scale: float,
    histories: list[tuple[np.ndarray, str]],
    beta: float,
) -> list[dict[str, float | int | str | bool]]:
    """Return sampled baseline and the complete AIM diagnostic factorial."""
    rows = [
        _diagnostic_row(
            suite=suite,
            context_id=context_id,
            probabilities=probabilities,
            rewards=rewards,
            reward_ratio=reward_ratio,
            critic_offset=critic_offset,
            intended_scale=intended_scale,
            normalizer="sampled",
            preconditioner="identity",
            statistic_order="lagged",
            prior_second_moment=None,
            prior_steps=0,
            history_profile="none",
            beta=beta,
        )
    ]
    for normalizer in ("rms", "max"):
        for statistic_order in ("lagged", "current"):
            rows.append(
                _diagnostic_row(
                    suite=suite,
                    context_id=context_id,
                    probabilities=probabilities,
                    rewards=rewards,
                    reward_ratio=reward_ratio,
                    critic_offset=critic_offset,
                    intended_scale=intended_scale,
                    normalizer=normalizer,
                    preconditioner="identity",
                    statistic_order=statistic_order,
                    prior_second_moment=None,
                    prior_steps=0,
                    history_profile="none",
                    beta=beta,
                )
            )
        for history, history_profile in histories:
            for statistic_order in ("lagged", "current"):
                rows.append(
                    _diagnostic_row(
                        suite=suite,
                        context_id=context_id,
                        probabilities=probabilities,
                        rewards=rewards,
                        reward_ratio=reward_ratio,
                        critic_offset=critic_offset,
                        intended_scale=intended_scale,
                        normalizer=normalizer,
                        preconditioner="lagged",
                        statistic_order=statistic_order,
                        prior_second_moment=history,
                        prior_steps=1,
                        history_profile=history_profile,
                        beta=beta,
                    )
                )
    return rows


def run_exact_diagnostics(output_dir: str | Path) -> dict[str, float | int]:
    """Write controlled two- and three-action exact diagnostics.

    Direction and sign are invariant to every positive intended scale. The
    three scales promised in the proposal are nevertheless explicit rows, with
    ``positive_scale_invariant`` documenting why they repeat direction values.
    Lagged-preconditioner rows exhaust every possible one-action history, and
    each lagged/current pair starts from identical preconditioner and TD-scale
    histories. The shared one-step scale history has an absolute TD sample of
    one, so its bias-corrected lagged scale is exactly one.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    beta = 0.999
    rows: list[dict[str, float | int | str | bool]] = []

    probabilities = np.linspace(0.02, 0.98, 97)
    reward_ratios = [1.05, 1.25, 2.0, 4.0]
    critic_offsets = [-1.0, 0.0, 0.5, 1.0]
    intended_scales = [0.001, 0.01, 0.1]
    for probability_index, p in enumerate(probabilities):
        probs = np.array([p, 1.0 - p])
        scores = tabular_scores(probs)
        histories = _one_step_histories(scores, beta)
        for ratio_index, ratio in enumerate(reward_ratios):
            rewards = np.array([ratio, 1.0])
            for offset_index, offset in enumerate(critic_offsets):
                context_id = f"two_{probability_index:02d}_{ratio_index}_{offset_index}"
                for intended_scale in intended_scales:
                    rows.extend(
                        _factorial_rows(
                            suite="two_action",
                            context_id=context_id,
                            probabilities=probs,
                            rewards=rewards,
                            reward_ratio=ratio,
                            critic_offset=offset,
                            intended_scale=intended_scale,
                            histories=histories,
                            beta=beta,
                        )
                    )

    contexts = [
        (np.array([0.78, 0.17, 0.05]), np.array([1.0, 0.8, -0.2])),
        (np.array([0.08, 0.31, 0.61]), np.array([-0.3, 1.0, 0.7])),
    ]
    for context_index, (probs, rewards) in enumerate(contexts):
        scores = tabular_scores(probs)
        histories = _one_step_histories(scores, beta)
        for offset_index, offset in enumerate(np.linspace(-0.5, 0.9, 29)):
            context_id = f"three_{context_index}_{offset_index:02d}"
            for intended_scale in intended_scales:
                rows.extend(
                    _factorial_rows(
                        suite="three_action",
                        context_id=context_id,
                        probabilities=probs,
                        rewards=rewards,
                        reward_ratio="",
                        critic_offset=float(offset),
                        intended_scale=intended_scale,
                        histories=histories,
                        beta=beta,
                    )
                )

    fieldnames = list(rows[0])
    with (output / "exact_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    sampled_two = [row for row in rows if row["suite"] == "two_action" and row["normalizer"] == "sampled"]
    unique_sampled_two = [row for row in sampled_two if row["intended_scale"] == intended_scales[0]]
    defined_sampled_two = [row for row in sampled_two if row["sign_comparison_defined"] is True]
    defined_unique_sampled_two = [row for row in unique_sampled_two if row["sign_comparison_defined"] is True]
    summary: dict[str, float | int] = {
        "csv_rows": len(rows),
        "two_action_unique_state_settings": len(unique_sampled_two),
        "two_action_scale_expanded_configurations": len(sampled_two),
        "two_action_defined_unique_state_settings": len(defined_unique_sampled_two),
        "two_action_defined_scale_expanded_configurations": len(defined_sampled_two),
        "two_action_degenerate_unique_state_settings": len(unique_sampled_two) - len(defined_unique_sampled_two),
        "two_action_degenerate_scale_expanded_configurations": len(sampled_two) - len(defined_sampled_two),
        "sampled_sign_reversal_unique_contexts": sum(
            row["sign_reversal"] is True for row in defined_unique_sampled_two
        ),
        "sampled_sign_reversals_scale_expanded": sum(row["sign_reversal"] is True for row in defined_sampled_two),
    }
    summary["sampled_sign_reversal_rate_defined_unique"] = (
        summary["sampled_sign_reversal_unique_contexts"] / summary["two_action_defined_unique_state_settings"]
    )
    summary["sampled_sign_reversal_rate_all_unique"] = (
        summary["sampled_sign_reversal_unique_contexts"] / summary["two_action_unique_state_settings"]
    )
    summary["sampled_sign_reversal_rate_defined_scale_expanded"] = (
        summary["sampled_sign_reversals_scale_expanded"]
        / summary["two_action_defined_scale_expanded_configurations"]
    )
    summary["sampled_sign_reversal_rate_all_scale_expanded"] = (
        summary["sampled_sign_reversals_scale_expanded"] / summary["two_action_scale_expanded_configurations"]
    )

    sampled_three_cosines = np.asarray(
        [row["cosine"] for row in rows if row["suite"] == "three_action" and row["normalizer"] == "sampled"],
        dtype=np.float64,
    )
    summary["three_action_sampled_min_cosine"] = float(sampled_three_cosines.min())
    summary["three_action_sampled_mean_cosine"] = float(sampled_three_cosines.mean())

    for suite in ("two_action", "three_action"):
        for normalizer in ("rms", "max"):
            for order in ("lagged", "current"):
                subset = [
                    row
                    for row in rows
                    if row["suite"] == suite
                    and row["normalizer"] == normalizer
                    and row["preconditioner"] == "lagged"
                    and row["statistic_order"] == order
                    and row["cosine_defined"] is True
                ]
                values = np.asarray([row["cosine"] for row in subset], dtype=np.float64)
                prefix = f"{suite}_{normalizer}_lagged_preconditioner_{order}_order"
                summary[f"{prefix}_min_cosine"] = float(values.min())
                summary[f"{prefix}_mean_cosine"] = float(values.mean())
    return summary
