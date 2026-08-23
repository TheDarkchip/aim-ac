"""Streaming actor-critic variants studied in AIM-AC."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .network import CategoricalPolicy, MLP, RunningStandardizer, ValueFunction

Array = NDArray[np.float64]
Method = Literal["fixed", "intentional", "aim_rms", "aim_max"]


@dataclass(frozen=True)
class AgentConfig:
    method: Method
    observation_dim: int
    action_dim: int
    seed: int
    hidden_dim: int = 32
    gamma: float = 0.99
    actor_step: float = 0.003
    critic_step: float = 0.003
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
    preconditioner: Literal["identity", "lagged"] = "lagged"
    statistic_order: Literal["lagged", "current"] = "lagged"

    def __post_init__(self) -> None:
        if self.method not in {"fixed", "intentional", "aim_rms", "aim_max"}:
            raise ValueError(f"unknown method: {self.method}")
        if self.preconditioner not in {"identity", "lagged"}:
            raise ValueError(f"unknown preconditioner: {self.preconditioner}")
        if self.statistic_order not in {"lagged", "current"}:
            raise ValueError(f"unknown statistic_order: {self.statistic_order}")
        for name, value in {
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        finite_nonnegative = {
            "actor_step": self.actor_step,
            "critic_step": self.critic_step,
            "hidden_gain": self.hidden_gain,
            "policy_output_gain": self.policy_output_gain,
            "critic_output_gain": self.critic_output_gain,
        }
        for name, value in finite_nonnegative.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.isfinite(self.gamma) or not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be finite and in [0, 1]")
        positive = {
            "epsilon": self.epsilon,
            "advantage_clip": self.advantage_clip,
            "critic_update_norm_cap": self.critic_update_norm_cap,
            "observation_clip": self.observation_clip,
            "observation_epsilon": self.observation_epsilon,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name, beta in {
            "beta_scale": self.beta_scale,
            "beta_preconditioner": self.beta_preconditioner,
        }.items():
            if not np.isfinite(beta) or not 0.0 <= beta < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")


@dataclass
class ExponentialScale:
    beta: float
    value: float = 0.0
    steps: int = 0

    def current(self) -> float:
        if self.steps == 0:
            return 1.0
        return self.value / (1.0 - self.beta**self.steps)

    def update(self, sample: float) -> None:
        self.value = self.beta * self.value + (1.0 - self.beta) * sample
        self.steps += 1


@dataclass
class LaggedDiagonalPreconditioner:
    """Bias-corrected RMS diagonal formed from already consumed gradients.

    At transition t, ``current`` returns P_{t-1}.  ``update`` implements

        nu_t = beta * nu_{t-1} + (1-beta) * g_t^2,
        P_t  = diag(1 / (sqrt(nu_t / (1-beta^t)) + epsilon)).
    """

    beta: float
    epsilon: float
    second_moment: Array
    steps: int = 0

    @classmethod
    def create(cls, size: int, beta: float, epsilon: float) -> "LaggedDiagonalPreconditioner":
        return cls(beta, epsilon, np.zeros(size))

    def current(self) -> Array:
        if self.steps == 0:
            return np.ones_like(self.second_moment)
        corrected = self.second_moment / (1.0 - self.beta**self.steps)
        return 1.0 / (np.sqrt(corrected) + self.epsilon)

    def update(self, gradient: Array) -> None:
        self.second_moment *= self.beta
        self.second_moment += (1.0 - self.beta) * gradient * gradient
        self.steps += 1


@dataclass(frozen=True)
class UpdateDiagnostics:
    td_error: float
    scaled_advantage: float
    normalizer: float
    local_kl: float
    max_abs_delta_log_probability: float
    first_order_max_abs_delta_log_probability: float
    first_order_bound_violation: bool
    nonlinear_bound_violation: bool
    sensitivity_imbalance: float


class StreamingActorCritic:
    """One actor update and one critic update per consumed transition.

    Both updates use the TD error divided by an exponential scale and clipped
    to ``[-advantage_clip, advantage_clip]``. With lagged ordering, the actor
    and critic consume the scale and preconditioner formed from past samples.
    The current-first ablation advances both statistics with the current
    transition before either update. The critic gradient-step norm is also
    capped by ``critic_update_norm_cap``.
    """

    def __init__(self, config: AgentConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)
        self.policy = CategoricalPolicy(
            MLP.initialize(
                config.observation_dim,
                config.hidden_dim,
                config.action_dim,
                rng,
                config.policy_output_gain,
                config.hidden_gain,
            )
        )
        self.critic = ValueFunction(
            MLP.initialize(
                config.observation_dim,
                config.hidden_dim,
                1,
                rng,
                config.critic_output_gain,
                config.hidden_gain,
            )
        )
        self.observations = RunningStandardizer.create(
            config.observation_dim,
            clip=config.observation_clip,
            epsilon=config.observation_epsilon,
        )
        self.td_scale = ExponentialScale(config.beta_scale)
        self.actor_preconditioner = LaggedDiagonalPreconditioner.create(
            self.policy.network.size, config.beta_preconditioner, config.epsilon
        )
        self.transitions_consumed = 0
        self.actor_updates = 0
        self.critic_updates = 0

    def normalized(self, raw_observation: Array) -> Array:
        return self.observations.transform(np.asarray(raw_observation, dtype=np.float64))

    def act(self, raw_observation: Array, rng: np.random.Generator) -> int:
        probabilities = self.policy.probabilities(self.normalized(raw_observation))
        return int(rng.choice(probabilities.size, p=probabilities))

    def _normalizer(self, probabilities: Array, scores: Array, diagonal: Array, action: int) -> tuple[float, Array]:
        gram = (scores * diagonal) @ scores.T
        epsilon = self.config.epsilon
        if self.config.method == "fixed":
            return 1.0, gram
        if self.config.method == "intentional":
            return float(gram[action, action] + epsilon), gram
        if self.config.method == "aim_rms":
            weights = np.outer(probabilities, probabilities)
            return float(np.sqrt(np.sum(weights * gram * gram)) + epsilon), gram
        if self.config.method == "aim_max":
            return float(np.max(np.abs(gram)) + epsilon), gram
        raise ValueError(f"unknown method: {self.config.method}")

    def update(
        self,
        raw_observation: Array,
        action: int,
        reward: float,
        raw_next_observation: Array,
        terminated: bool,
    ) -> UpdateDiagnostics:
        cfg = self.config
        observation = self.normalized(raw_observation)
        next_observation = self.normalized(raw_next_observation)
        old_log_probabilities = self.policy.log_probabilities(observation)
        old_probabilities, scores = self.policy.all_scores(observation)
        sampled_score = scores[action]

        value = self.critic.value(observation)
        bootstrap = 0.0 if terminated else self.critic.value(next_observation)
        td_error = float(reward + cfg.gamma * bootstrap - value)

        if cfg.statistic_order == "current":
            self.td_scale.update(abs(td_error))
            if cfg.preconditioner == "lagged":
                self.actor_preconditioner.update(sampled_score)

        diagonal = np.ones_like(sampled_score)
        if cfg.preconditioner == "lagged":
            diagonal = self.actor_preconditioner.current()
        scaled_advantage = float(
            np.clip(
                td_error / (self.td_scale.current() + cfg.epsilon),
                -cfg.advantage_clip,
                cfg.advantage_clip,
            )
        )

        normalizer, gram = self._normalizer(old_probabilities, scores, diagonal, action)
        actor_scale = cfg.actor_step * scaled_advantage
        if cfg.method != "fixed":
            actor_scale /= normalizer
        actor_update = actor_scale * diagonal * sampled_score
        first_order_changes = scores @ actor_update
        self.policy.network.add_(actor_update)
        self.actor_updates += 1

        critic_gradient = self.critic.gradient(observation)
        critic_update = cfg.critic_step * scaled_advantage * critic_gradient
        critic_norm = np.linalg.norm(critic_update)
        if critic_norm > cfg.critic_update_norm_cap:
            critic_update /= critic_norm / cfg.critic_update_norm_cap
        self.critic.network.add_(critic_update)
        self.critic_updates += 1

        if cfg.statistic_order == "lagged":
            self.td_scale.update(abs(td_error))
            if cfg.preconditioner == "lagged":
                self.actor_preconditioner.update(sampled_score)
        self.observations.observe(np.asarray(raw_observation, dtype=np.float64))
        self.transitions_consumed += 1

        new_log_probabilities = self.policy.log_probabilities(observation)
        log_ratio = new_log_probabilities - old_log_probabilities
        local_kl = float(np.sum(old_probabilities * (old_log_probabilities - new_log_probabilities)))
        max_change = float(np.max(np.abs(log_ratio)))
        first_order_max = float(np.max(np.abs(first_order_changes)))
        intended_bound = cfg.actor_step * abs(scaled_advantage)
        positive_sensitivities = np.abs(np.diag(gram))
        nonzero = positive_sensitivities[positive_sensitivities > cfg.epsilon]
        imbalance = float(positive_sensitivities.max() / nonzero.min()) if nonzero.size else 1.0
        return UpdateDiagnostics(
            td_error=td_error,
            scaled_advantage=scaled_advantage,
            normalizer=normalizer,
            local_kl=max(local_kl, 0.0),
            max_abs_delta_log_probability=max_change,
            first_order_max_abs_delta_log_probability=first_order_max,
            first_order_bound_violation=bool(cfg.method == "aim_max" and first_order_max > intended_bound + 1e-9),
            nonlinear_bound_violation=bool(cfg.method == "aim_max" and max_change > intended_bound * 1.05 + 1e-9),
            sensitivity_imbalance=imbalance,
        )

    def audit(self) -> None:
        if not (self.transitions_consumed == self.actor_updates == self.critic_updates):
            raise AssertionError(
                f"streaming protocol broken: transitions={self.transitions_consumed}, "
                f"actor={self.actor_updates}, critic={self.critic_updates}"
            )

    def state_dict(self) -> dict[str, object]:
        return {
            "config": asdict(self.config),
            "policy": self.policy.network.params.copy(),
            "critic": self.critic.network.params.copy(),
            "observation_count": self.observations.count,
            "observation_mean": self.observations.mean.copy(),
            "observation_sum_squares": self.observations.sum_squares.copy(),
            "preconditioner_second_moment": self.actor_preconditioner.second_moment.copy(),
            "preconditioner_steps": self.actor_preconditioner.steps,
            "td_scale_value": self.td_scale.value,
            "td_scale_steps": self.td_scale.steps,
            "transitions_consumed": self.transitions_consumed,
        }
