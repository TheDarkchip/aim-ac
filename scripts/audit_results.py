"""Verify control artifacts and the explicit exact-diagnostic domain."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from aim_ac.diagnostics import scaled_advantages
from aim_ac.experiment import load_manifest


ROOT = Path(__file__).resolve().parents[1]
STUDIES = {"pilot": (108, 20_000), "main": (180, 250_000), "ablations": (60, 250_000)}
REQUIRED = {"complete.json", "metadata.json", "episodes.csv", "diagnostics.npz", "weights.npz"}


def csv_bool(value: str) -> bool:
    if value not in {"True", "False"}:
        raise AssertionError(f"expected CSV boolean, found {value!r}")
    return value == "True"


def audit_run(run_dir: Path, expected_steps: int) -> None:
    missing = REQUIRED - {path.name for path in run_dir.iterdir()}
    assert not missing, f"{run_dir}: missing {sorted(missing)}"
    metadata = json.loads((run_dir / "metadata.json").read_text())
    complete = json.loads((run_dir / "complete.json").read_text())
    assert metadata == complete, f"{run_dir}: completion record differs from metadata"
    assert metadata["run_name"] == run_dir.name
    assert metadata["spec"]["steps"] == expected_steps
    for counter in ("transitions_consumed", "actor_updates", "critic_updates"):
        assert metadata[counter] == expected_steps, f"{run_dir}: incorrect {counter}"

    with np.load(run_dir / "diagnostics.npz") as data:
        values = data["values"]
        assert values.shape == (expected_steps, 9), f"{run_dir}: diagnostic shape {values.shape}"
        assert len(data["names"]) == values.shape[1]
        assert np.isfinite(values).all(), f"{run_dir}: non-finite diagnostic"
    with np.load(run_dir / "weights.npz") as data:
        assert data.files
        assert all(np.isfinite(data[name]).all() for name in data.files), f"{run_dir}: non-finite weight"

    with (run_dir / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(row["environment_step"]) for row in rows]
    assert steps == sorted(steps) and (not steps or steps[-1] <= expected_steps)


def main() -> None:
    audited_steps = 0
    for name, (expected_runs, expected_steps) in STUDIES.items():
        run_dirs = sorted(path for path in (ROOT / "results" / name).iterdir() if path.is_dir())
        assert len(run_dirs) == expected_runs, f"{name}: expected {expected_runs} runs, found {len(run_dirs)}"
        manifest_names = {spec.run_name for spec in load_manifest(ROOT / "configs" / f"{name}.yaml")}
        assert {path.name for path in run_dirs} == manifest_names, f"{name}: outputs do not match manifest"
        for run_dir in run_dirs:
            audit_run(run_dir, expected_steps)
        audited_steps += expected_runs * expected_steps

    diagnostic_path = ROOT / "results" / "diagnostics" / "exact_diagnostics.csv"
    with diagnostic_path.open() as stream:
        diagnostic_rows = list(csv.DictReader(stream))
    assert len(diagnostic_rows) == 63_486
    required_columns = {
        "suite",
        "context_id",
        "configuration_id",
        "intended_scale",
        "normalizer",
        "preconditioner",
        "statistic_order",
        "statistic_order_applicable",
        "current_first_components",
        "history_steps",
        "preconditioner_beta",
        "prior_second_moment",
        "td_error_vector",
        "reference_advantage_vector",
        "update_advantage_vector",
        "td_scale_history_profile",
        "td_scale_history_steps",
        "td_scale_beta",
        "prior_td_scale_accumulator",
        "reference_defined",
        "cosine_defined",
        "cosine",
        "sign_comparison_defined",
        "sign_reversal",
    }
    assert required_columns <= set(diagnostic_rows[0]), "exact diagnostic is missing factor/validity columns"
    assert len({row["configuration_id"] for row in diagnostic_rows}) == len(diagnostic_rows)
    finite_columns = {
        "p_action_1",
        "critic_offset",
        "intended_scale",
        "history_steps",
        "preconditioner_beta",
        "td_scale_history_steps",
        "td_scale_beta",
        "prior_td_scale_accumulator",
        "reference_norm",
        "update_norm",
        "reference_logit_difference",
        "update_logit_difference",
    }
    assert all(
        np.isfinite(float(row[column]))
        for row in diagnostic_rows
        for column in finite_columns
        if row.get(column) not in {"", None}
    )
    assert {float(row["intended_scale"]) for row in diagnostic_rows} == {0.001, 0.01, 0.1}
    assert all(csv_bool(row["positive_scale_invariant"]) for row in diagnostic_rows)
    assert all(
        csv_bool(row["statistic_order_applicable"]) == (row["normalizer"] != "sampled")
        for row in diagnostic_rows
    )
    assert {row["td_scale_history_profile"] for row in diagnostic_rows} == {"previous_abs_td_1"}
    assert {int(row["td_scale_history_steps"]) for row in diagnostic_rows} == {1}
    assert np.allclose([float(row["prior_td_scale_accumulator"]) for row in diagnostic_rows], 0.001)

    two_action = [row for row in diagnostic_rows if row["suite"] == "two_action"]
    three_action = [row for row in diagnostic_rows if row["suite"] == "three_action"]
    two_action_counts = Counter(row["context_id"] for row in two_action)
    three_action_counts = Counter(row["context_id"] for row in three_action)
    assert len(two_action_counts) == 1_552 and set(two_action_counts.values()) == {39}
    assert len(three_action_counts) == 58 and set(three_action_counts.values()) == {51}

    expected_factorial = {
        (normalizer, preconditioner, order)
        for normalizer in ("rms", "max")
        for preconditioner in ("identity", "lagged")
        for order in ("lagged", "current")
    }
    for suite_rows in (two_action, three_action):
        actual_factorial = {
            (row["normalizer"], row["preconditioner"], row["statistic_order"])
            for row in suite_rows
            if row["normalizer"] != "sampled"
        }
        assert actual_factorial == expected_factorial

    history_pairs: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in diagnostic_rows:
        if row["normalizer"] == "sampled" or row["preconditioner"] != "lagged":
            continue
        key = (
            row["suite"],
            row["context_id"],
            row["intended_scale"],
            row["normalizer"],
            row["history_profile"],
        )
        history_pairs.setdefault(key, []).append(row)
    assert history_pairs
    assert all({row["statistic_order"] for row in pair} == {"lagged", "current"} for pair in history_pairs.values())
    assert all(len({row["prior_second_moment"] for row in pair}) == 1 for pair in history_pairs.values())

    undefined_cosines = 0
    for row in diagnostic_rows:
        probabilities = np.fromstring(row["probability_vector"], sep=";")
        rewards = np.fromstring(row["reward_vector"], sep=";")
        td_errors = np.fromstring(row["td_error_vector"], sep=";")
        reference_advantages = np.fromstring(row["reference_advantage_vector"], sep=";")
        update_advantages = np.fromstring(row["update_advantage_vector"], sep=";")
        expected_actions = 2 if row["suite"] == "two_action" else 3
        assert (
            probabilities.size
            == rewards.size
            == td_errors.size
            == reference_advantages.size
            == update_advantages.size
            == expected_actions
        )
        assert np.isfinite(probabilities).all() and np.isclose(probabilities.sum(), 1.0)
        assert np.isfinite(rewards).all()
        assert np.allclose(td_errors, rewards - float(row["critic_offset"]))
        scale_kwargs = {
            "prior_accumulator": float(row["prior_td_scale_accumulator"]),
            "prior_steps": int(row["td_scale_history_steps"]),
            "beta": float(row["td_scale_beta"]),
        }
        assert np.allclose(
            reference_advantages,
            scaled_advantages(td_errors, statistic_order="lagged", **scale_kwargs),
        )
        assert np.allclose(
            update_advantages,
            scaled_advantages(td_errors, statistic_order=row["statistic_order"], **scale_kwargs),
        )
        expected_components = (
            "none"
            if row["statistic_order"] == "lagged"
            else "td_scale_and_preconditioner"
            if row["preconditioner"] == "lagged"
            else "td_scale"
        )
        assert row["current_first_components"] == expected_components
        if row["preconditioner"] == "lagged":
            second_moment = np.fromstring(row["prior_second_moment"], sep=";")
            assert second_moment.size == expected_actions and np.isfinite(second_moment).all()
            assert int(row["history_steps"]) == 1
        else:
            assert row["prior_second_moment"] == "" and int(row["history_steps"]) == 0

        cosine_defined = csv_bool(row["cosine_defined"])
        reference_defined = csv_bool(row["reference_defined"])
        if cosine_defined:
            assert reference_defined and np.isfinite(float(row["cosine"]))
        else:
            assert row["cosine"] == ""
            undefined_cosines += 1

        sign_defined = csv_bool(row["sign_comparison_defined"])
        if sign_defined:
            csv_bool(row["sign_reversal"])
        else:
            assert row["sign_reversal"] == ""

    sampled_two = [row for row in two_action if row["normalizer"] == "sampled"]
    defined_sampled_two = [row for row in sampled_two if csv_bool(row["sign_comparison_defined"])]
    assert len(sampled_two) == 4_656
    assert len({row["context_id"] for row in sampled_two}) == 1_552
    assert len(defined_sampled_two) == 2_328
    assert len({row["context_id"] for row in defined_sampled_two}) == 776
    assert sum(csv_bool(row["sign_reversal"]) for row in defined_sampled_two) == 510
    assert len({row["context_id"] for row in defined_sampled_two if csv_bool(row["sign_reversal"])}) == 170

    exact_direction_rows = [
        row
        for row in diagnostic_rows
        if row["normalizer"] in {"rms", "max"}
        and csv_bool(row["cosine_defined"])
        and row["statistic_order"] == "lagged"
    ]
    assert exact_direction_rows
    assert all(np.isclose(float(row["cosine"]), 1.0) for row in exact_direction_rows)

    print(
        f"Audited 348 runs and {audited_steps:,} control transitions; control arrays and weights are finite. "
        f"Audited {len(diagnostic_rows):,} exact rows; all defined values are finite and "
        f"{undefined_cosines:,} undefined cosines are explicitly flagged."
    )


if __name__ == "__main__":
    main()
