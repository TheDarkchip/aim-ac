import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from aim_ac import analysis


def _write_episodes(run_dir: Path, returns: list[float], steps: int = 100) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "episodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["episode", "environment_step", "return", "length"])
        for index, episode_return in enumerate(returns, start=1):
            writer.writerow([index - 1, index * steps // len(returns), episode_return, steps // len(returns)])


def _write_main_run(
    root: Path,
    environment: str,
    method: str,
    seed: int,
    diagnostics: np.ndarray,
    final_return: float,
    wall_seconds: float,
) -> None:
    run_name = f"{environment}-{method}-seed{seed}"
    run_dir = root / run_name
    transitions = int(diagnostics.shape[0])
    _write_episodes(run_dir, [final_return - 2.0, final_return - 1.0, final_return], steps=transitions)
    np.savez_compressed(run_dir / "diagnostics.npz", values=diagnostics, names=np.asarray(analysis.DIAGNOSTIC_NAMES))
    record = {
        "spec": {
            "environment": environment,
            "method": method,
            "seed": seed,
            "actor_step": 0.01,
            "steps": transitions,
        },
        "run_name": run_name,
        "auc_per_step": final_return - 0.5,
        "wall_seconds": wall_seconds,
        "transitions_consumed": transitions,
        "actor_updates": transitions,
        "critic_updates": transitions,
    }
    (run_dir / "complete.json").write_text(json.dumps(record))


def test_study_manifests_use_disjoint_explicit_seed_sets(tmp_path):
    frozen = {
        f"{environment}/{method}": 0.001
        for environment in analysis.ENVIRONMENTS
        for method in analysis.METHODS
    }
    frozen_path = tmp_path / "frozen.yaml"
    frozen_path.write_text(yaml.safe_dump({"steps": frozen}))
    main_path = tmp_path / "main.yaml"
    ablation_path = tmp_path / "ablations.yaml"

    analysis.build_main_manifest(frozen_path, main_path)
    analysis.build_ablation_manifest(frozen_path, ablation_path)

    main = yaml.safe_load(main_path.read_text())
    ablations = yaml.safe_load(ablation_path.read_text())
    assert {run["seed"] for run in main["runs"]} == set(analysis.EVALUATION_SEEDS)
    assert {run["seed"] for run in ablations["runs"]} == set(analysis.ABLATION_SEEDS)
    assert not set(analysis.PILOT_SEEDS) & set(analysis.EVALUATION_SEEDS)
    assert not set(analysis.PILOT_SEEDS) & set(analysis.ABLATION_SEEDS)
    assert not set(analysis.EVALUATION_SEEDS) & set(analysis.ABLATION_SEEDS)
    assert len(main["runs"]) == 3 * 4 * 15
    assert len(ablations["runs"]) == 6 * 10


def test_publication_summary_exposes_all_promised_metrics_and_exact_maxima(tmp_path, monkeypatch):
    environment = "TestEnv-v0"
    monkeypatch.setattr(analysis, "ENVIRONMENTS", [environment])
    monkeypatch.setattr(analysis, "METHODS", ["fixed", "aim_max"])
    monkeypatch.setattr(analysis, "EVALUATION_SEEDS", (3, 4, 5))
    monkeypatch.setattr(analysis, "PILOT_SEEDS", (0, 1, 2))
    monkeypatch.setattr(analysis, "FAILURE_THRESHOLDS", {environment: 15.0})
    monkeypatch.setattr(analysis, "LEARNING_CURVE_POINTS", 5)

    root = tmp_path / "main"
    imbalance_columns = (
        np.asarray([1.0, 2.0, 1_000.0]),
        np.asarray([1.0, 3.0, 1_000_000.0]),
        np.asarray([1.0, 4.0, 1_000_000_000.0]),
    )
    for method in analysis.METHODS:
        for index, seed in enumerate(analysis.EVALUATION_SEEDS):
            local_kl = np.asarray([0.1, 0.2, 7.0 + 2.0 * index])
            max_change = np.asarray([0.2, 0.3, 13.0 + 3.0 * index])
            diagnostics = np.column_stack(
                [
                    local_kl,
                    max_change,
                    np.asarray([0.0, 1.0, 0.0]),
                    np.asarray([0.0, 0.0, 1.0]),
                    imbalance_columns[index],
                ]
            )
            _write_main_run(
                root,
                environment,
                method,
                seed,
                diagnostics,
                final_return=10.0 * index,
                wall_seconds=10.0 if method == "fixed" else 15.0,
            )

    # Seeds outside the evaluation set must not affect the publication results.
    excluded_seed = np.column_stack(
        [np.ones(3), np.ones(3), np.zeros(3), np.zeros(3), np.ones(3)]
    )
    _write_main_run(
        root,
        environment,
        "aim_max",
        0,
        excluded_seed,
        final_return=10_000.0,
        wall_seconds=1.0,
    )

    output = tmp_path / "summary" / "main_results.csv"
    rows = analysis.summarize_main(root, output)
    row = next(item for item in rows if item["method"] == "aim_max")

    assert tuple(next(csv.reader(output.open()))) == analysis.MAIN_SUMMARY_FIELDS
    assert row["n_evaluation_seeds"] == 3
    assert row["return_auc_per_environment_transition_seed_median"] == pytest.approx(9.5)
    assert row["final_20_episode_return_seed_median"] == pytest.approx(9.0)
    assert row["final_return_seed_failure_rate"] == pytest.approx(2.0 / 3.0)
    assert row["local_state_conditional_kl_observed_max"] == pytest.approx(11.0)
    assert row["max_abs_delta_log_probability_observed_max"] == pytest.approx(19.0)
    assert row["first_order_bound_violation_count"] == 3
    assert row["first_order_bound_violation_transition_rate"] == pytest.approx(1.0 / 3.0)
    assert row["nonlinear_bound_violation_count"] == 3
    assert row["sensitivity_imbalance_update_mean"] == pytest.approx(
        np.mean(np.concatenate(imbalance_columns))
    )
    assert row["sensitivity_imbalance_run_median_seed_median"] == pytest.approx(3.0)
    assert row["sensitivity_imbalance_run_p99_seed_median"] == pytest.approx(
        np.quantile(imbalance_columns[1], 0.99)
    )
    assert row["log10_sensitivity_imbalance_run_p99_seed_median"] == pytest.approx(
        np.quantile(np.log10(imbalance_columns[1]), 0.99)
    )
    assert row["instrumented_runtime_ratio_vs_fixed"] == pytest.approx(1.5)
    assert row["instrumented_runtime_difference_vs_fixed_percent"] == pytest.approx(50.0)

    curve_path = output.with_name("main_learning_curves.csv")
    with curve_path.open() as stream:
        curve_rows = list(csv.DictReader(stream))
    assert len(curve_rows) == 2 * 4
    assert {int(row["environment_transition"]) for row in curve_rows} == {0, 1, 2, 3}

    schema = json.loads(output.with_suffix(".schema.json").read_text())
    assert schema["evaluation_seeds"] == [3, 4, 5]
    definitions = schema["tables"][output.name]["columns"]
    assert set(analysis.MAIN_SUMMARY_FIELDS) == set(definitions)
    assert "Maximum" in definitions["max_abs_delta_log_probability_observed_max"]
    assert "Non-robust" in definitions["sensitivity_imbalance_update_mean"]
    assert "not a production-overhead benchmark" in definitions["instrumented_wall_seconds_per_run_mean"]


def test_diagnostic_summary_rejects_nonfinite_and_nonboolean_values(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    values = np.column_stack([np.ones(3), np.ones(3), np.asarray([0.0, 0.5, 1.0]), np.zeros(3), np.ones(3)])
    np.savez_compressed(run_dir / "diagnostics.npz", values=values, names=np.asarray(analysis.DIAGNOSTIC_NAMES))
    with pytest.raises(ValueError, match="non-Boolean"):
        analysis._diagnostic_summary(run_dir)

    values[1, 0] = np.nan
    np.savez_compressed(run_dir / "diagnostics.npz", values=values, names=np.asarray(analysis.DIAGNOSTIC_NAMES))
    with pytest.raises(ValueError, match="non-finite"):
        analysis._diagnostic_summary(run_dir)


def test_ablation_summary_uses_only_disjoint_ablation_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "ABLATION_SEEDS", (18, 19))
    root = tmp_path / "ablations"
    variants = [
        ("aim_rms", "lagged", "lagged"),
        ("aim_max", "lagged", "lagged"),
        ("aim_rms", "identity", "lagged"),
        ("aim_max", "identity", "lagged"),
        ("aim_rms", "lagged", "current"),
        ("aim_max", "lagged", "current"),
    ]
    for method, preconditioner, order in variants:
        for seed in (0, *analysis.ABLATION_SEEDS):
            run_name = f"{method}-{preconditioner}-{order}-{seed}"
            run_dir = root / run_name
            _write_episodes(run_dir, [10_000.0 if seed == 0 else float(seed)])
            record = {
                "spec": {
                    "environment": "Acrobot-v1",
                    "method": method,
                    "seed": seed,
                    "actor_step": 0.01,
                    "steps": 100,
                    "preconditioner": preconditioner,
                    "statistic_order": order,
                },
                "run_name": run_name,
                "transitions_consumed": 100,
                "actor_updates": 100,
                "critic_updates": 100,
            }
            (run_dir / "complete.json").write_text(json.dumps(record))

    rows = analysis.summarize_ablation(root, tmp_path / "ablation_results.csv")
    assert len(rows) == 6
    assert all(row["median_final_return"] == pytest.approx(18.5) for row in rows)
