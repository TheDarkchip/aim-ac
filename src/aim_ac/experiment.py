"""Reproducible control experiments and manifest execution."""

from __future__ import annotations

import csv
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml

from .algorithm import AgentConfig, StreamingActorCritic


@dataclass(frozen=True)
class RunSpec:
    environment: str
    method: str
    seed: int
    steps: int
    actor_step: float
    critic_step: float
    output_dir: str
    hidden_dim: int = 32
    gamma: float = 0.99
    beta_scale: float = 0.999
    beta_preconditioner: float = 0.999
    epsilon: float = 1e-8
    advantage_clip: float = 1.0
    critic_update_norm_cap: float = 1.0
    observation_clip: float = 5.0
    observation_epsilon: float = 1e-8
    hidden_gain: float = float(np.sqrt(2.0))
    policy_output_gain: float = 0.01
    critic_output_gain: float = 1.0
    preconditioner: str = "lagged"
    statistic_order: str = "lagged"

    def __post_init__(self) -> None:
        if not self.environment.strip():
            raise ValueError("environment must be non-empty")
        if not self.output_dir.strip():
            raise ValueError("output_dir must be non-empty")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps <= 0:
            raise ValueError("steps must be a positive integer")
        # Validate every behavior-affecting field using the same checks as the
        # eventual agent. Environment-derived dimensions are positive dummies.
        _agent_config(self, observation_dim=1, action_dim=1)

    @property
    def run_name(self) -> str:
        step = f"{self.actor_step:.6g}".replace(".", "p")
        suffix = f"-{self.preconditioner}-{self.statistic_order}" if (
            self.preconditioner != "lagged" or self.statistic_order != "lagged"
        ) else ""
        return f"{self.environment}-{self.method}-a{step}-s{self.seed}{suffix}"


def _package_versions() -> dict[str, str]:
    names = ["aim-ac", "gymnasium", "numpy", "scipy", "matplotlib", "PyYAML"]
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in names:
        try:
            result[name] = version(name)
        except Exception:
            result[name] = "local"
    return result


def _atomic_json(path: Path, content: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _agent_config(spec: RunSpec, observation_dim: int, action_dim: int) -> AgentConfig:
    return AgentConfig(
        method=spec.method,  # type: ignore[arg-type]
        observation_dim=observation_dim,
        action_dim=action_dim,
        seed=spec.seed,
        hidden_dim=spec.hidden_dim,
        gamma=spec.gamma,
        actor_step=spec.actor_step,
        critic_step=spec.critic_step,
        beta_scale=spec.beta_scale,
        beta_preconditioner=spec.beta_preconditioner,
        epsilon=spec.epsilon,
        advantage_clip=spec.advantage_clip,
        critic_update_norm_cap=spec.critic_update_norm_cap,
        observation_clip=spec.observation_clip,
        observation_epsilon=spec.observation_epsilon,
        hidden_gain=spec.hidden_gain,
        policy_output_gain=spec.policy_output_gain,
        critic_output_gain=spec.critic_output_gain,
        preconditioner=spec.preconditioner,  # type: ignore[arg-type]
        statistic_order=spec.statistic_order,  # type: ignore[arg-type]
    )


def _validate_completed_run(spec: RunSpec, metadata: dict[str, Any], done_path: Path) -> None:
    """Reject a same-name completion produced by a different resolved spec."""

    required_artifacts = {"metadata.json", "episodes.csv", "diagnostics.npz", "weights.npz"}
    missing = sorted(name for name in required_artifacts if not (done_path.parent / name).is_file())
    if missing:
        raise ValueError(f"existing completed run at {done_path.parent} is missing artifacts: {missing}")
    try:
        stored_metadata = json.loads((done_path.parent / "metadata.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot validate metadata for completed run at {done_path.parent}") from error
    if stored_metadata != metadata:
        raise ValueError(f"completion record and metadata differ at {done_path.parent}")

    try:
        stored_spec = RunSpec(**metadata["spec"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"cannot validate existing completed run at {done_path}") from error
    if asdict(stored_spec) != asdict(spec):
        raise ValueError(
            f"existing completed run at {done_path.parent} has a different specification; "
            "use overwrite=True or a different output directory"
        )

    for counter in ("transitions_consumed", "actor_updates", "critic_updates"):
        if metadata.get(counter) != spec.steps:
            raise ValueError(
                f"existing completed run at {done_path.parent} has invalid {counter}: "
                f"{metadata.get(counter)!r}, expected {spec.steps}"
            )

    stored_config = metadata.get("agent_config")
    if stored_config is None:
        return  # No configuration fields are available to validate.
    try:
        expected_config = asdict(
            _agent_config(
                spec,
                observation_dim=int(stored_config["observation_dim"]),
                action_dim=int(stored_config["action_dim"]),
            )
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"cannot validate existing agent config at {done_path}") from error
    if stored_config != expected_config:
        raise ValueError(
            f"existing completed run at {done_path.parent} has a different agent configuration; "
            "use overwrite=True or a different output directory"
        )


def run_control(spec: RunSpec, overwrite: bool = False) -> dict[str, Any]:
    """Run one fully streaming seed and persist raw arrays plus weights."""

    run_dir = Path(spec.output_dir) / spec.run_name
    done_path = run_dir / "complete.json"
    if done_path.exists():
        if not overwrite:
            metadata = json.loads(done_path.read_text())
            _validate_completed_run(spec, metadata, done_path)
            return metadata
        # A completion marker must describe a fully written run. Remove it
        # before an intentional rerun so interruption cannot expose stale data
        # as a valid completion.
        done_path.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make(spec.environment)
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(env.action_space.n)
    agent = StreamingActorCritic(_agent_config(spec, observation_dim, action_dim))
    action_rng = np.random.default_rng(spec.seed + 1_000_003)
    observation, _ = env.reset(seed=spec.seed)
    env.action_space.seed(spec.seed + 17)
    episode_return = 0.0
    episode_length = 0
    episodes: list[tuple[int, int, float, int]] = []

    diagnostic_names = [
        "td_error",
        "scaled_advantage",
        "normalizer",
        "local_kl",
        "max_abs_delta_log_probability",
        "first_order_max_abs_delta_log_probability",
        "first_order_bound_violation",
        "nonlinear_bound_violation",
        "sensitivity_imbalance",
    ]
    diagnostics = np.empty((spec.steps, len(diagnostic_names)), dtype=np.float32)
    started = time.perf_counter()
    for step in range(1, spec.steps + 1):
        action = agent.act(observation, action_rng)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        diag = agent.update(observation, action, float(reward), next_observation, bool(terminated))
        diagnostics[step - 1] = np.asarray(
            [
                diag.td_error,
                diag.scaled_advantage,
                diag.normalizer,
                diag.local_kl,
                diag.max_abs_delta_log_probability,
                diag.first_order_max_abs_delta_log_probability,
                diag.first_order_bound_violation,
                diag.nonlinear_bound_violation,
                diag.sensitivity_imbalance,
            ],
            dtype=np.float32,
        )
        episode_return += float(reward)
        episode_length += 1
        if terminated or truncated:
            episodes.append((len(episodes), step, episode_return, episode_length))
            observation, _ = env.reset()
            episode_return = 0.0
            episode_length = 0
        else:
            observation = next_observation
    wall_seconds = time.perf_counter() - started
    env.close()
    agent.audit()

    with (run_dir / "episodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["episode", "environment_step", "return", "length"])
        writer.writerows(episodes)
    np.savez_compressed(run_dir / "diagnostics.npz", values=diagnostics, names=np.asarray(diagnostic_names))
    state = agent.state_dict()
    np.savez_compressed(
        run_dir / "weights.npz",
        policy=state["policy"],
        critic=state["critic"],
        observation_mean=state["observation_mean"],
        observation_sum_squares=state["observation_sum_squares"],
        preconditioner_second_moment=state["preconditioner_second_moment"],
    )
    metadata = {
        "spec": asdict(spec),
        "agent_config": state["config"],
        "run_name": spec.run_name,
        "episodes": len(episodes),
        "final_20_mean_return": float(np.mean([row[2] for row in episodes[-20:]])) if episodes else float("nan"),
        "auc_per_step": _episode_auc(episodes, spec.steps),
        "wall_seconds": wall_seconds,
        "transitions_consumed": agent.transitions_consumed,
        "actor_updates": agent.actor_updates,
        "critic_updates": agent.critic_updates,
        "versions": _package_versions(),
    }
    _atomic_json(run_dir / "metadata.json", metadata)
    _atomic_json(done_path, metadata)
    return metadata


def _episode_auc(episodes: list[tuple[int, int, float, int]], total_steps: int) -> float:
    if not episodes:
        return float("nan")
    x = np.asarray([0] + [row[1] for row in episodes] + [total_steps], dtype=float)
    y_values = [episodes[0][2]] + [row[2] for row in episodes] + [episodes[-1][2]]
    return float(np.trapezoid(np.asarray(y_values, dtype=float), x) / total_steps)


def load_manifest(path: str | Path) -> list[RunSpec]:
    content = yaml.safe_load(Path(path).read_text())
    defaults = content.get("defaults", {})
    return [RunSpec(**(defaults | item)) for item in content["runs"]]


def run_manifest(path: str | Path, workers: int, overwrite: bool = False) -> list[dict[str, Any]]:
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    specs = load_manifest(path)
    targets: dict[Path, RunSpec] = {}
    for spec in specs:
        target = (Path(spec.output_dir) / spec.run_name).resolve()
        if target in targets:
            raise ValueError(f"manifest contains duplicate run target: {target}")
        targets[target] = spec
    results: list[dict[str, Any]] = []
    if workers == 1:
        return [run_control(spec, overwrite=overwrite) for spec in specs]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_control, spec, overwrite): spec for spec in specs}
        for future in as_completed(futures):
            results.append(future.result())
    return results


def write_manifest(path: str | Path, defaults: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    Path(path).write_text(yaml.safe_dump({"defaults": defaults, "runs": runs}, sort_keys=False))
