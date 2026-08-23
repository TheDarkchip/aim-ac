"""Pilot selection, bootstrap summaries, learning curves, and plots."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from .experiment import write_manifest

ENVIRONMENTS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
METHODS = ["fixed", "intentional", "aim_rms", "aim_max"]
PILOT_SEEDS = tuple(range(3))
EVALUATION_SEEDS = tuple(range(3, 18))
ABLATION_SEEDS = tuple(range(18, 28))
MAIN_TRANSITIONS = 250_000
LEARNING_CURVE_POINTS = 251
BOOTSTRAP_SEED = 20260823
COLORS = {"fixed": "#5B6770", "intentional": "#D55E00", "aim_rms": "#0072B2", "aim_max": "#009E73"}
LABELS = {"fixed": "Fixed", "intentional": "Sampled", "aim_rms": "AIM-RMS", "aim_max": "AIM-Max"}
FAILURE_THRESHOLDS = {"CartPole-v1": 100.0, "Acrobot-v1": -250.0, "MountainCar-v0": -150.0}

DIAGNOSTIC_NAMES = (
    "local_kl",
    "max_abs_delta_log_probability",
    "first_order_bound_violation",
    "nonlinear_bound_violation",
    "sensitivity_imbalance",
)

MAIN_SUMMARY_FIELDS = (
    "environment",
    "method",
    "actor_step_size",
    "n_evaluation_seeds",
    "environment_transitions_per_seed",
    "return_auc_per_environment_transition_seed_median",
    "final_20_episode_return_seed_median",
    "final_20_episode_return_seed_bootstrap_95_ci_low",
    "final_20_episode_return_seed_bootstrap_95_ci_high",
    "final_return_failure_threshold",
    "final_return_seed_failure_rate",
    "diagnostic_update_count",
    "local_state_conditional_kl_update_mean",
    "local_state_conditional_kl_run_p99_seed_mean",
    "local_state_conditional_kl_run_p99_seed_median",
    "local_state_conditional_kl_observed_max",
    "max_abs_delta_log_probability_update_mean",
    "max_abs_delta_log_probability_run_p99_seed_mean",
    "max_abs_delta_log_probability_run_p99_seed_median",
    "max_abs_delta_log_probability_observed_max",
    "first_order_bound_violation_count",
    "first_order_bound_violation_transition_rate",
    "nonlinear_bound_violation_count",
    "nonlinear_bound_violation_transition_rate",
    "sensitivity_imbalance_update_mean",
    "sensitivity_imbalance_run_median_seed_median",
    "sensitivity_imbalance_run_p99_seed_median",
    "log10_sensitivity_imbalance_run_median_seed_median",
    "log10_sensitivity_imbalance_run_p99_seed_median",
    "instrumented_wall_seconds_per_run_mean",
    "instrumented_runtime_ratio_vs_fixed",
    "instrumented_runtime_difference_vs_fixed_percent",
)

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def _save_figure(figure: plt.Figure, output: Path, stem: str) -> None:
    """Write identical vector and raster renderings from one figure object."""

    svg_path = output / f"{stem}.svg"
    figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.04)
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n"
    )
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    figure.savefig(output / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.04)


def load_metadata(root: str | Path) -> list[dict[str, Any]]:
    return [json.loads(path.read_text()) for path in sorted(Path(root).glob("*/complete.json"))]


def freeze_pilot(pilot_dir: str | Path, output_path: str | Path) -> dict[str, float]:
    records = load_metadata(pilot_dir)
    grouped: dict[tuple[str, str, float], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        spec = record["spec"]
        seed = int(spec["seed"])
        if seed in PILOT_SEEDS:
            grouped[(spec["environment"], spec["method"], float(spec["actor_step"]))][seed].append(
                float(record["auc_per_step"])
            )
    frozen: dict[str, float] = {}
    audit_rows = []
    for environment in ENVIRONMENTS:
        for method in METHODS:
            candidates = []
            for (candidate_environment, candidate_method, step), by_seed in grouped.items():
                complete = set(by_seed) == set(PILOT_SEEDS) and all(len(values) == 1 for values in by_seed.values())
                if candidate_environment == environment and candidate_method == method and complete:
                    values = [by_seed[seed][0] for seed in PILOT_SEEDS]
                    candidates.append((float(np.mean(values)), -step, step, float(np.std(values))))
                    audit_rows.append(
                        {"environment": environment, "method": method, "actor_step": step, "mean_auc": np.mean(values), "std_auc": np.std(values)}
                    )
            if len(candidates) != 3:
                raise ValueError(f"pilot incomplete for {environment}/{method}: {len(candidates)} settings")
            frozen[f"{environment}/{method}"] = max(candidates)[2]
    Path(output_path).write_text(
        yaml.safe_dump(
            {
                "selection_metric": f"mean episodic-return AUC across pilot seeds {list(PILOT_SEEDS)}",
                "steps": frozen,
            },
            sort_keys=False,
        )
    )
    audit_path = Path(output_path).with_suffix(".csv")
    with audit_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit_rows)
    return frozen


def build_main_manifest(frozen_path: str | Path, output_path: str | Path) -> None:
    frozen = yaml.safe_load(Path(frozen_path).read_text())["steps"]
    runs = [
        {"environment": environment, "method": method, "seed": seed, "actor_step": frozen[f"{environment}/{method}"]}
        for environment in ENVIRONMENTS
        for method in METHODS
        for seed in EVALUATION_SEEDS
    ]
    write_manifest(output_path, {"steps": MAIN_TRANSITIONS, "critic_step": 0.003, "output_dir": "results/main"}, runs)


def build_ablation_manifest(frozen_path: str | Path, output_path: str | Path) -> None:
    frozen = yaml.safe_load(Path(frozen_path).read_text())["steps"]
    variants = [
        ("aim_rms", "lagged", "lagged"),
        ("aim_max", "lagged", "lagged"),
        ("aim_rms", "identity", "lagged"),
        ("aim_max", "identity", "lagged"),
        ("aim_rms", "lagged", "current"),
        ("aim_max", "lagged", "current"),
    ]
    runs = [
        {
            "environment": "Acrobot-v1",
            "method": method,
            "seed": seed,
            "actor_step": frozen[f"Acrobot-v1/{method}"],
            "preconditioner": preconditioner,
            "statistic_order": order,
        }
        for method, preconditioner, order in variants
        for seed in ABLATION_SEEDS
    ]
    write_manifest(output_path, {"steps": MAIN_TRANSITIONS, "critic_step": 0.003, "output_dir": "results/ablations"}, runs)


def _episode_rows(run_dir: Path) -> list[dict[str, float]]:
    with (run_dir / "episodes.csv").open() as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def _final_return(run_dir: Path, window: int = 20) -> float:
    rows = _episode_rows(run_dir)
    return float(np.mean([row["return"] for row in rows[-window:]])) if rows else float("nan")


def _bootstrap_median(values: np.ndarray, rng: np.random.Generator, samples: int = 10_000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("bootstrap values must be a non-empty finite vector")
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    draws = rng.choice(values, size=(samples, values.size), replace=True)
    medians = np.median(draws, axis=1)
    return float(np.median(values)), float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))


def _evaluation_records(
    metadata: Iterable[dict[str, Any]], environment: str, method: str
) -> list[dict[str, Any]]:
    """Return the designated evaluation seed set in seed order.

    Publication summaries and plots use only the preregistered evaluation seeds;
    records from other study phases are outside this selection.
    """

    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in metadata:
        spec = record["spec"]
        if spec["environment"] == environment and spec["method"] == method:
            seed = int(spec["seed"])
            if seed in EVALUATION_SEEDS:
                by_seed[seed].append(record)
    missing = [seed for seed in EVALUATION_SEEDS if seed not in by_seed]
    duplicates = [seed for seed, records in by_seed.items() if len(records) != 1]
    if missing or duplicates:
        raise ValueError(
            f"main study incomplete for {environment}/{method}: "
            f"missing evaluation seeds={missing}, duplicate evaluation seeds={duplicates}"
        )
    records = [by_seed[seed][0] for seed in EVALUATION_SEEDS]
    signatures = set()
    for record in records:
        spec = dict(record["spec"])
        spec.pop("seed", None)
        spec.pop("output_dir", None)
        signatures.add(json.dumps(spec, sort_keys=True, separators=(",", ":")))
        expected_steps = int(record["spec"]["steps"])
        for counter in ("transitions_consumed", "actor_updates", "critic_updates"):
            if record.get(counter) != expected_steps:
                raise ValueError(
                    f"invalid {counter} for {environment}/{method}/seed {record['spec']['seed']}: "
                    f"{record.get(counter)!r}, expected {expected_steps}"
                )
    actor_steps = {float(record["spec"]["actor_step"]) for record in records}
    transition_counts = {int(record["spec"]["steps"]) for record in records}
    if len(signatures) != 1:
        raise ValueError(
            f"inconsistent resolved main-study configuration for {environment}/{method}"
        )
    if next(iter(actor_steps)) <= 0.0 or next(iter(transition_counts)) <= 0:
        raise ValueError(f"non-positive main-study step size or transition budget for {environment}/{method}")
    return records


def _diagnostic_summary(run_dir: Path) -> dict[str, float | int]:
    """Summarize one run while retaining robust sensitivity statistics.

    ``sensitivity_imbalance`` is the raw per-update ratio saved by the agent:
    largest divided by smallest above-epsilon absolute diagonal cross-action
    sensitivity. Its arithmetic mean is retained, but the publication-facing
    robust summaries are the per-run median and p99 (and their base-10 logs).
    """

    with np.load(run_dir / "diagnostics.npz") as data:
        names = [str(value) for value in data["names"]]
        values = np.asarray(data["values"])
    missing = [name for name in DIAGNOSTIC_NAMES if name not in names]
    if missing:
        raise ValueError(f"missing diagnostics in {run_dir}: {missing}")
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != len(names):
        raise ValueError(f"invalid diagnostic array shape in {run_dir}: {values.shape}")

    columns = {name: values[:, names.index(name)].astype(float) for name in DIAGNOSTIC_NAMES}
    nonfinite = [name for name, column in columns.items() if not np.all(np.isfinite(column))]
    if nonfinite:
        raise ValueError(f"non-finite diagnostics in {run_dir}: {nonfinite}")
    if np.any(columns["local_kl"] < 0.0) or np.any(columns["max_abs_delta_log_probability"] < 0.0):
        raise ValueError(f"negative divergence or policy-change diagnostic in {run_dir}")
    if np.any(columns["sensitivity_imbalance"] < 1.0):
        raise ValueError(f"sensitivity imbalance below its mathematical minimum in {run_dir}")

    result: dict[str, float | int] = {"update_count": int(values.shape[0])}
    for name in ("local_kl", "max_abs_delta_log_probability"):
        column = columns[name]
        result[f"{name}_sum"] = float(np.sum(column, dtype=np.float64))
        result[f"{name}_p99"] = float(np.quantile(column, 0.99))
        result[f"{name}_max"] = float(np.max(column))
    for name in ("first_order_bound_violation", "nonlinear_bound_violation"):
        column = columns[name]
        if not np.all(np.isin(column, (0.0, 1.0))):
            raise ValueError(f"non-Boolean bound-violation diagnostic in {run_dir}: {name}")
        result[f"{name}_count"] = int(np.sum(column, dtype=np.int64))

    imbalance = columns["sensitivity_imbalance"]
    log_imbalance = np.log10(imbalance)
    result.update(
        {
            "sensitivity_imbalance_sum": float(np.sum(imbalance, dtype=np.float64)),
            "sensitivity_imbalance_median": float(np.median(imbalance)),
            "sensitivity_imbalance_p99": float(np.quantile(imbalance, 0.99)),
            "log10_sensitivity_imbalance_median": float(np.median(log_imbalance)),
            "log10_sensitivity_imbalance_p99": float(np.quantile(log_imbalance, 0.99)),
        }
    )
    return result


def _publication_schema(summary_name: str, curve_name: str) -> dict[str, Any]:
    """Machine-readable definitions for the generated publication tables."""

    columns = {
        "environment": "Gymnasium environment identifier.",
        "method": "Actor step-size method identifier.",
        "actor_step_size": "Frozen actor step size selected by the pilot.",
        "n_evaluation_seeds": "Number of disjoint evaluation seeds in the row.",
        "environment_transitions_per_seed": "Control transitions executed by each evaluation seed.",
        "return_auc_per_environment_transition_seed_median": (
            "Median across evaluation seeds of trapezoidal episodic-return area over episode-completion transitions, "
            "with first/last returns extended to the run endpoints, divided by the run transition budget."
        ),
        "final_20_episode_return_seed_median": "Median across seeds of each run's mean return over its final 20 completed episodes.",
        "final_20_episode_return_seed_bootstrap_95_ci_low": "2.5th percentile of a 10,000-resample seed bootstrap of the final-return median.",
        "final_20_episode_return_seed_bootstrap_95_ci_high": "97.5th percentile of a 10,000-resample seed bootstrap of the final-return median.",
        "final_return_failure_threshold": "Environment-specific threshold applied to each seed's final-20-episode mean return.",
        "final_return_seed_failure_rate": "Fraction of evaluation seeds strictly below final_return_failure_threshold.",
        "diagnostic_update_count": "Total actor updates pooled across evaluation seeds for the row.",
        "local_state_conditional_kl_update_mean": "Arithmetic mean across all updates of KL(pi_old(.|s) || pi_new(.|s)) at the current state.",
        "local_state_conditional_kl_run_p99_seed_mean": "Mean across seeds of each run's 99th percentile local state-conditional KL.",
        "local_state_conditional_kl_run_p99_seed_median": "Median across seeds of each run's 99th percentile local state-conditional KL.",
        "local_state_conditional_kl_observed_max": "Maximum local state-conditional KL observed across every update and seed.",
        "max_abs_delta_log_probability_update_mean": "Arithmetic mean across all updates of max_b |log pi_new(b|s)-log pi_old(b|s)|.",
        "max_abs_delta_log_probability_run_p99_seed_mean": "Mean across seeds of each run's 99th percentile max absolute action log-probability change.",
        "max_abs_delta_log_probability_run_p99_seed_median": "Median across seeds of each run's 99th percentile max absolute action log-probability change.",
        "max_abs_delta_log_probability_observed_max": "Maximum action log-probability change observed across every update and seed.",
        "first_order_bound_violation_count": "Number of AIM-Max updates flagged as violating its first-order bound; zero by definition for other methods.",
        "first_order_bound_violation_transition_rate": "first_order_bound_violation_count divided by diagnostic_update_count.",
        "nonlinear_bound_violation_count": "Number of AIM-Max updates whose realized change exceeded 1.05 times its first-order target; zero by definition for other methods.",
        "nonlinear_bound_violation_transition_rate": "nonlinear_bound_violation_count divided by diagnostic_update_count.",
        "sensitivity_imbalance_update_mean": (
            "Non-robust arithmetic mean of the raw per-update ratio max(diag(|H|))/"
            "min_{diag(|H|)>epsilon}(diag(|H|)); retained for traceability."
        ),
        "sensitivity_imbalance_run_median_seed_median": "Median across seeds of each run's median raw sensitivity-imbalance ratio.",
        "sensitivity_imbalance_run_p99_seed_median": "Median across seeds of each run's 99th percentile raw sensitivity-imbalance ratio.",
        "log10_sensitivity_imbalance_run_median_seed_median": "Median across seeds of each run's median log10 raw sensitivity-imbalance ratio.",
        "log10_sensitivity_imbalance_run_p99_seed_median": "Median across seeds of each run's 99th percentile log10 raw sensitivity-imbalance ratio.",
        "instrumented_wall_seconds_per_run_mean": (
            "Arithmetic mean wall-clock seconds across evaluation seeds. Every method runs the same all-action "
            "diagnostic instrumentation, so this is not a production-overhead benchmark."
        ),
        "instrumented_runtime_ratio_vs_fixed": (
            "instrumented_wall_seconds_per_run_mean divided by the equally instrumented fixed-step mean in the same environment."
        ),
        "instrumented_runtime_difference_vs_fixed_percent": (
            "100 times (instrumented_runtime_ratio_vs_fixed - 1); descriptive and hardware-specific."
        ),
    }
    curve_columns = {
        "environment": "Gymnasium environment identifier.",
        "method": "Actor step-size method identifier.",
        "environment_transition": "Common evenly spaced interpolation grid in environment transitions.",
        "return_20_episode_trailing_mean_seed_median": (
            "Median across seeds of the plotted trailing-20-episode return curve; each seed is linearly interpolated "
            "between episode completions with its first and last smoothed values extended to the run endpoints."
        ),
        "return_20_episode_trailing_mean_seed_q25": "25th percentile across seeds of that plotted return curve.",
        "return_20_episode_trailing_mean_seed_q75": "75th percentile across seeds of that plotted return curve.",
        "n_evaluation_seeds": "Number of disjoint evaluation seeds contributing to the curve point.",
    }
    return {
        "schema_version": 1,
        "bootstrap_rng_seed": BOOTSTRAP_SEED,
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "pilot_seeds_excluded": list(PILOT_SEEDS),
        "raw_diagnostics": (
            "Per-update values remain in each run's diagnostics.npz. Sensitivity imbalance is the largest divided by "
            "smallest above-epsilon absolute diagonal cross-action sensitivity."
        ),
        "tables": {
            summary_name: {"primary_key": ["environment", "method"], "columns": columns},
            curve_name: {"primary_key": ["environment", "method", "environment_transition"], "columns": curve_columns},
        },
    }


def _learning_curve_grid(transitions: int) -> np.ndarray:
    if transitions <= 0:
        raise ValueError(f"transition budget must be positive, got {transitions}")
    points = min(LEARNING_CURVE_POINTS, transitions + 1)
    return np.rint(np.linspace(0, transitions, points)).astype(int)


def summarize_learning_curves(
    main_dir: str | Path,
    output_csv: str | Path,
    metadata: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Write the exact tidy seed-aggregated curves used by ``plot_main``."""

    root = Path(main_dir)
    records_all = load_metadata(root) if metadata is None else metadata
    rows: list[dict[str, Any]] = []
    for environment in ENVIRONMENTS:
        for method in METHODS:
            records = _evaluation_records(records_all, environment, method)
            transitions = int(records[0]["spec"]["steps"])
            grid = _learning_curve_grid(transitions)
            curves = np.stack([_smoothed_curve(root / record["run_name"], grid) for record in records])
            if not np.all(np.isfinite(curves)):
                raise ValueError(f"non-finite learning curve for {environment}/{method}")
            median = np.median(curves, axis=0)
            low, high = np.quantile(curves, [0.25, 0.75], axis=0)
            for transition, center, q25, q75 in zip(grid, median, low, high):
                rows.append(
                    {
                        "environment": environment,
                        "method": method,
                        "environment_transition": int(transition),
                        "return_20_episode_trailing_mean_seed_median": float(center),
                        "return_20_episode_trailing_mean_seed_q25": float(q25),
                        "return_20_episode_trailing_mean_seed_q75": float(q75),
                        "n_evaluation_seeds": len(EVALUATION_SEEDS),
                    }
                )
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize_main(main_dir: str | Path, output_csv: str | Path) -> list[dict[str, Any]]:
    root = Path(main_dir)
    metadata = load_metadata(root)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows: list[dict[str, Any]] = []
    for environment in ENVIRONMENTS:
        for method in METHODS:
            records = _evaluation_records(metadata, environment, method)
            run_dirs = [root / record["run_name"] for record in records]
            finals = np.asarray([_final_return(path) for path in run_dirs])
            median, low, high = _bootstrap_median(finals, rng)
            diagnostics = [_diagnostic_summary(path) for path in run_dirs]
            expected_updates = int(records[0]["spec"]["steps"])
            partial = [
                int(record["spec"]["seed"])
                for record, diagnostic in zip(records, diagnostics)
                if int(diagnostic["update_count"]) != expected_updates
            ]
            if partial:
                raise ValueError(f"partial diagnostic arrays for {environment}/{method}, seeds={partial}")
            aucs = np.asarray([record["auc_per_step"] for record in records], dtype=float)
            wall_seconds = np.asarray([record["wall_seconds"] for record in records], dtype=float)
            if not np.all(np.isfinite(aucs)):
                raise ValueError(f"non-finite return AUC for {environment}/{method}")
            if not np.all(np.isfinite(wall_seconds)) or np.any(wall_seconds <= 0.0):
                raise ValueError(f"invalid wall-clock measurements for {environment}/{method}")
            update_count = int(sum(int(d["update_count"]) for d in diagnostics))
            first_order_count = int(sum(int(d["first_order_bound_violation_count"]) for d in diagnostics))
            nonlinear_count = int(sum(int(d["nonlinear_bound_violation_count"]) for d in diagnostics))
            local_kl_p99s = np.asarray([float(d["local_kl_p99"]) for d in diagnostics])
            max_change_p99s = np.asarray([float(d["max_abs_delta_log_probability_p99"]) for d in diagnostics])
            rows.append(
                {
                    "environment": environment,
                    "method": method,
                    "actor_step_size": records[0]["spec"]["actor_step"],
                    "n_evaluation_seeds": len(EVALUATION_SEEDS),
                    "environment_transitions_per_seed": records[0]["spec"]["steps"],
                    "return_auc_per_environment_transition_seed_median": float(
                        np.median(aucs)
                    ),
                    "final_20_episode_return_seed_median": median,
                    "final_20_episode_return_seed_bootstrap_95_ci_low": low,
                    "final_20_episode_return_seed_bootstrap_95_ci_high": high,
                    "final_return_failure_threshold": FAILURE_THRESHOLDS[environment],
                    "final_return_seed_failure_rate": float(np.mean(finals < FAILURE_THRESHOLDS[environment])),
                    "diagnostic_update_count": update_count,
                    "local_state_conditional_kl_update_mean": float(
                        sum(float(d["local_kl_sum"]) for d in diagnostics) / update_count
                    ),
                    "local_state_conditional_kl_run_p99_seed_mean": float(np.mean(local_kl_p99s)),
                    "local_state_conditional_kl_run_p99_seed_median": float(np.median(local_kl_p99s)),
                    "local_state_conditional_kl_observed_max": float(max(float(d["local_kl_max"]) for d in diagnostics)),
                    "max_abs_delta_log_probability_update_mean": float(
                        sum(float(d["max_abs_delta_log_probability_sum"]) for d in diagnostics) / update_count
                    ),
                    "max_abs_delta_log_probability_run_p99_seed_mean": float(np.mean(max_change_p99s)),
                    "max_abs_delta_log_probability_run_p99_seed_median": float(np.median(max_change_p99s)),
                    "max_abs_delta_log_probability_observed_max": float(
                        max(float(d["max_abs_delta_log_probability_max"]) for d in diagnostics)
                    ),
                    "first_order_bound_violation_count": first_order_count,
                    "first_order_bound_violation_transition_rate": first_order_count / update_count,
                    "nonlinear_bound_violation_count": nonlinear_count,
                    "nonlinear_bound_violation_transition_rate": nonlinear_count / update_count,
                    "sensitivity_imbalance_update_mean": float(
                        sum(float(d["sensitivity_imbalance_sum"]) for d in diagnostics) / update_count
                    ),
                    "sensitivity_imbalance_run_median_seed_median": float(
                        np.median([d["sensitivity_imbalance_median"] for d in diagnostics])
                    ),
                    "sensitivity_imbalance_run_p99_seed_median": float(
                        np.median([d["sensitivity_imbalance_p99"] for d in diagnostics])
                    ),
                    "log10_sensitivity_imbalance_run_median_seed_median": float(
                        np.median([d["log10_sensitivity_imbalance_median"] for d in diagnostics])
                    ),
                    "log10_sensitivity_imbalance_run_p99_seed_median": float(
                        np.median([d["log10_sensitivity_imbalance_p99"] for d in diagnostics])
                    ),
                    "instrumented_wall_seconds_per_run_mean": float(np.mean(wall_seconds)),
                }
            )
    for environment in ENVIRONMENTS:
        environment_rows = [row for row in rows if row["environment"] == environment]
        fixed_seconds = float(
            next(
                row["instrumented_wall_seconds_per_run_mean"]
                for row in environment_rows
                if row["method"] == "fixed"
            )
        )
        if not np.isfinite(fixed_seconds) or fixed_seconds <= 0.0:
            raise ValueError(f"invalid fixed-step wall-clock baseline for {environment}: {fixed_seconds}")
        for row in environment_rows:
            ratio = float(row["instrumented_wall_seconds_per_run_mean"]) / fixed_seconds
            row["instrumented_runtime_ratio_vs_fixed"] = ratio
            row["instrumented_runtime_difference_vs_fixed_percent"] = 100.0 * (ratio - 1.0)

    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(MAIN_SUMMARY_FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    curve_path = path.with_name("main_learning_curves.csv")
    summarize_learning_curves(root, curve_path, metadata=metadata)
    schema_path = path.with_suffix(".schema.json")
    schema_path.write_text(json.dumps(_publication_schema(path.name, curve_path.name), indent=2) + "\n")
    return rows


def _smoothed_curve(run_dir: Path, grid: np.ndarray, window: int = 20) -> np.ndarray:
    rows = _episode_rows(run_dir)
    if not rows:
        return np.full_like(grid, np.nan, dtype=float)
    steps = np.asarray([row["environment_step"] for row in rows])
    returns = np.asarray([row["return"] for row in rows])
    kernel = np.ones(window) / window
    smooth = np.convolve(returns, kernel, mode="full")[: returns.size]
    counts = np.minimum(np.arange(1, returns.size + 1), window)
    smooth *= window / counts
    return np.interp(grid, steps, smooth, left=smooth[0], right=smooth[-1])


def plot_main(main_dir: str | Path, output_dir: str | Path) -> None:
    root, output = Path(main_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(root)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.0))
    for axis, environment in zip(axes, ENVIRONMENTS):
        for method in METHODS:
            records = _evaluation_records(metadata, environment, method)
            grid = _learning_curve_grid(int(records[0]["spec"]["steps"]))
            curves = np.stack([_smoothed_curve(root / record["run_name"], grid) for record in records])
            median = np.nanmedian(curves, axis=0)
            low, high = np.nanquantile(curves, [0.25, 0.75], axis=0)
            axis.plot(grid / 1000, median, color=COLORS[method], label=LABELS[method], linewidth=2.0)
            axis.fill_between(grid / 1000, low, high, color=COLORS[method], alpha=0.15, linewidth=0)
        axis.set_title(environment.replace("-v1", "").replace("-v0", ""))
        axis.set_xlabel("Environment transitions (thousands)")
        axis.grid(alpha=0.2, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Episode return (20-episode mean)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.31, wspace=0.24)
    _save_figure(fig, output, "learning_curves")
    plt.close(fig)


def plot_supporting(
    main_summary_csv: str | Path,
    ablation_summary_csv: str | Path,
    output_dir: str | Path,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with Path(main_summary_csv).open() as stream:
        main = list(csv.DictReader(stream))
    with Path(ablation_summary_csv).open() as stream:
        ablations = list(csv.DictReader(stream))

    p = np.linspace(0.02, 0.98, 400)
    sampled = p * 2.0 / (1.0 - p) - (1.0 - p) / p
    sampled /= np.nanmax(np.abs(sampled))
    reference = 2.0 * p * (1.0 - p)
    aim = reference / np.max(reference)
    fig, axis = plt.subplots(figsize=(7.2, 3.15), constrained_layout=True)
    axis.axhline(0, color="#333333", linewidth=0.8)
    axis.plot(p, aim, color=COLORS["aim_max"], linewidth=2.2, label="Reference / AIM (scaled)")
    axis.plot(p, sampled, color=COLORS["intentional"], linewidth=2.2, label="Sampled normalizer")
    boundary = 1.0 / (np.sqrt(2.0) + 1.0)
    # The curves are only evaluated on the diagnostic sweep p in [0.02, 0.98].
    # The sign region is analytic, so shade it all the way to the y-axis and to
    # its exact boundary instead of visually implying that it starts at p=0.02.
    shade_p = np.linspace(0.0, boundary, 200)
    axis.fill_between(
        shade_p,
        -1.0,
        0.0,
        facecolor="#FCEFE4",
        edgecolor=COLORS["intentional"],
        hatch="////",
        linewidth=0,
        alpha=0.55,
    )
    axis.annotate(
        "wrong direction",
        xy=(boundary / 2.0, -0.78),
        ha="center",
        va="center",
        color=COLORS["intentional"],
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
    )
    axis.set_title("Two-action diagnostic: expected update direction", pad=8)
    axis.set(
        xlabel="Probability of the better action $p$",
        ylabel="Expected logit-difference update\n(normalized)",
        xlim=(0.0, 1.0),
        ylim=(-1.0, 1.05),
    )
    axis.set_xticks(
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"],
    )
    axis.grid(alpha=0.2, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right", ncol=1)
    _save_figure(fig, output, "exact_direction")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7))
    for axis, environment in zip(axes, ENVIRONMENTS):
        rows = [row for row in main if row["environment"] == environment]
        y = np.arange(len(METHODS))[::-1]
        medians = np.asarray(
            [float(next(row["final_20_episode_return_seed_median"] for row in rows if row["method"] == method)) for method in METHODS]
        )
        lows = np.asarray(
            [
                float(next(row["final_20_episode_return_seed_bootstrap_95_ci_low"] for row in rows if row["method"] == method))
                for method in METHODS
            ]
        )
        highs = np.asarray(
            [
                float(next(row["final_20_episode_return_seed_bootstrap_95_ci_high"] for row in rows if row["method"] == method))
                for method in METHODS
            ]
        )
        for row_y, method, median, low, high in zip(y, METHODS, medians, lows, highs):
            axis.hlines(row_y, low, high, color=COLORS[method], linewidth=4, alpha=0.38)
            axis.scatter(median, row_y, color=COLORS[method], s=68, edgecolor="white", linewidth=0.8, zorder=3)
        axis.set_yticks(y, [LABELS[m] for m in METHODS])
        axis.set_title(environment.replace("-v1", "").replace("-v0", ""))
        axis.set_xlabel("Final return")
        axis.grid(axis="x", alpha=0.2, linewidth=0.7)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    fig.suptitle("Median final 20-episode return with 95% seed-bootstrap intervals", y=0.99, fontsize=13)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.82, bottom=0.18, wspace=0.40)
    _save_figure(fig, output, "final_returns")
    plt.close(fig)

    # Match the poster frame's 1829.45:790 aspect ratio so the shared SVG is
    # displayed at its natural proportions in both poster and report.
    fig, axis = plt.subplots(figsize=(8.57, 3.7), constrained_layout=True)
    width = 0.18
    x = np.arange(len(ENVIRONMENTS))
    for index, method in enumerate(METHODS):
        values = [
            float(
                next(
                    row["max_abs_delta_log_probability_run_p99_seed_mean"]
                    for row in main
                    if row["environment"] == environment and row["method"] == method
                )
            )
            for environment in ENVIRONMENTS
        ]
        axis.bar(x + (index - 1.5) * width, values, width, color=COLORS[method], label=LABELS[method])
    axis.set_yscale("log")
    axis.set_xticks(x, [environment.split("-")[0] for environment in ENVIRONMENTS])
    axis.set_ylabel("Mean across seeds of p99 max $|\\Delta\\log\\pi|$")
    axis.grid(axis="y", alpha=0.2, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="upper right")
    _save_figure(fig, output, "policy_change")
    plt.close(fig)

    labels, medians, iqrs, colors = [], [], [], []
    for method in ["aim_rms", "aim_max"]:
        order = [
            ("lagged", "lagged", "lagged $P$"),
            ("identity", "lagged", "identity $P$"),
            ("lagged", "current", "current-first $m,P$"),
        ]
        for preconditioner, statistic_order, suffix in order:
            row = next(r for r in ablations if r["method"] == method and r["preconditioner"] == preconditioner and r["statistic_order"] == statistic_order)
            labels.append(f"{LABELS[method]}\n{suffix}")
            medians.append(float(row["median_final_return"]))
            iqrs.append(float(row["iqr_final_return"]) / 2.0)
            colors.append(COLORS[method])
    fig, axis = plt.subplots(figsize=(7.0, 3.25), constrained_layout=True)
    positions = np.arange(len(labels))
    axis.bar(positions, medians, color=colors, alpha=0.9)
    axis.errorbar(positions, medians, yerr=iqrs, fmt="none", ecolor="#222222", capsize=3, linewidth=1.0)
    axis.set_xticks(positions, labels, fontsize=8)
    axis.set_ylabel("Acrobot final return\n(median; half-IQR error bar)")
    axis.grid(axis="y", alpha=0.2)
    _save_figure(fig, output, "ablations")
    plt.close(fig)


def summarize_ablation(ablation_dir: str | Path, output_csv: str | Path) -> list[dict[str, Any]]:
    root = Path(ablation_dir)
    metadata = load_metadata(root)
    grouped: dict[tuple[str, str, str], dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in metadata:
        spec = record["spec"]
        seed = int(spec["seed"])
        if spec["environment"] == "Acrobot-v1" and seed in ABLATION_SEEDS:
            grouped[(spec["method"], spec["preconditioner"], spec["statistic_order"])][seed].append(record)
    rows = []
    expected_variants = [
        ("aim_rms", "lagged", "lagged"),
        ("aim_max", "lagged", "lagged"),
        ("aim_rms", "identity", "lagged"),
        ("aim_max", "identity", "lagged"),
        ("aim_rms", "lagged", "current"),
        ("aim_max", "lagged", "current"),
    ]
    for key in expected_variants:
        by_seed = grouped[key]
        missing = [seed for seed in ABLATION_SEEDS if seed not in by_seed]
        duplicates = [seed for seed, records in by_seed.items() if len(records) != 1]
        if missing or duplicates:
            raise ValueError(
                f"ablation incomplete for {key}: missing seeds={missing}, duplicate seeds={duplicates}"
            )
        records = [by_seed[seed][0] for seed in ABLATION_SEEDS]
        finals = np.asarray([_final_return(root / record["run_name"]) for record in records])
        signatures = set()
        for record in records:
            spec = dict(record["spec"])
            spec.pop("seed", None)
            spec.pop("output_dir", None)
            signatures.add(json.dumps(spec, sort_keys=True, separators=(",", ":")))
            expected_steps = int(record["spec"]["steps"])
            for counter in ("transitions_consumed", "actor_updates", "critic_updates"):
                if record.get(counter) != expected_steps:
                    raise ValueError(
                        f"invalid {counter} for ablation {key}/seed {record['spec']['seed']}: "
                        f"{record.get(counter)!r}, expected {expected_steps}"
                    )
        actor_steps = {float(record["spec"]["actor_step"]) for record in records}
        transition_counts = {int(record["spec"]["steps"]) for record in records}
        if len(signatures) != 1 or not np.all(np.isfinite(finals)):
            raise ValueError(
                f"inconsistent or non-finite ablation data for {key}: "
                f"actor_steps={sorted(actor_steps)}, transitions={sorted(transition_counts)}"
            )
        rows.append(
            {
                "method": key[0],
                "preconditioner": key[1],
                "statistic_order": key[2],
                "median_final_return": float(np.median(finals)),
                "iqr_final_return": float(np.subtract(*np.quantile(finals, [0.75, 0.25]))),
                "failure_rate": float(np.mean(finals < FAILURE_THRESHOLDS["Acrobot-v1"])),
            }
        )
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows
