"""Create the predeclared experiment manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

from aim_ac.experiment import write_manifest

ENVIRONMENTS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
METHODS = ["fixed", "intentional", "aim_rms", "aim_max"]
PILOT_STEPS = [0.0003, 0.003, 0.03]


def pilot(path: Path) -> None:
    runs = [
        {"environment": environment, "method": method, "seed": seed, "actor_step": step}
        for environment in ENVIRONMENTS
        for method in METHODS
        for step in PILOT_STEPS
        for seed in range(3)
    ]
    write_manifest(
        path,
        {"steps": 20_000, "critic_step": 0.003, "output_dir": "results/pilot"},
        runs,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["pilot"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.kind == "pilot":
        pilot(args.path)


if __name__ == "__main__":
    main()
