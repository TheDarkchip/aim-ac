"""Command-line entry points."""

from __future__ import annotations

import argparse
import json

from .analysis import (
    build_ablation_manifest,
    build_main_manifest,
    freeze_pilot,
    plot_main,
    plot_supporting,
    summarize_ablation,
    summarize_main,
)
from .diagnostics import run_exact_diagnostics
from .experiment import RunSpec, run_control, run_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aim-ac")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run one control seed")
    run.add_argument("--environment", required=True)
    run.add_argument("--method", choices=["fixed", "intentional", "aim_rms", "aim_max"], required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--steps", type=int, required=True)
    run.add_argument("--actor-step", type=float, required=True)
    run.add_argument("--critic-step", type=float, default=0.003)
    run.add_argument("--output-dir", default="results/raw")
    run.add_argument("--preconditioner", choices=["identity", "lagged"], default="lagged")
    run.add_argument("--statistic-order", choices=["lagged", "current"], default="lagged")
    run.add_argument("--overwrite", action="store_true")

    manifest = subparsers.add_parser("run-manifest", help="run a YAML manifest")
    manifest.add_argument("path")
    manifest.add_argument("--workers", type=int, default=1)
    manifest.add_argument("--overwrite", action="store_true")

    exact = subparsers.add_parser("diagnostics", help="enumerate exact bandit expectations")
    exact.add_argument("--output-dir", default="results/diagnostics")

    freeze = subparsers.add_parser("freeze-pilot", help="select and freeze pilot step sizes")
    freeze.add_argument("pilot_dir")
    freeze.add_argument("output_path")
    manifests = subparsers.add_parser("build-study-manifests")
    manifests.add_argument("frozen_path")
    manifests.add_argument("main_path")
    manifests.add_argument("ablation_path")
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--main-dir", default="results/main")
    analyze.add_argument("--ablation-dir", default="results/ablations")
    analyze.add_argument("--summary-dir", default="results/summary")
    analyze.add_argument("--figure-dir", default="figures")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        result = run_control(
            RunSpec(
                environment=args.environment,
                method=args.method,
                seed=args.seed,
                steps=args.steps,
                actor_step=args.actor_step,
                critic_step=args.critic_step,
                output_dir=args.output_dir,
                preconditioner=args.preconditioner,
                statistic_order=args.statistic_order,
            ),
            overwrite=args.overwrite,
        )
    elif args.command == "run-manifest":
        records = run_manifest(args.path, args.workers, args.overwrite)
        result = {"completed_runs": len(records), "manifest": args.path}
    elif args.command == "diagnostics":
        result = run_exact_diagnostics(args.output_dir)
    elif args.command == "freeze-pilot":
        result = freeze_pilot(args.pilot_dir, args.output_path)
    elif args.command == "build-study-manifests":
        build_main_manifest(args.frozen_path, args.main_path)
        build_ablation_manifest(args.frozen_path, args.ablation_path)
        result = {"main": args.main_path, "ablations": args.ablation_path}
    else:
        from pathlib import Path

        summary = Path(args.summary_dir)
        summary.mkdir(parents=True, exist_ok=True)
        result = {
            "main": summarize_main(args.main_dir, summary / "main_results.csv"),
            "ablations": summarize_ablation(args.ablation_dir, summary / "ablation_results.csv"),
        }
        plot_main(args.main_dir, args.figure_dir)
        plot_supporting(summary / "main_results.csv", summary / "ablation_results.csv", args.figure_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
