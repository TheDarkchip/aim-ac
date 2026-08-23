"""Small NumPy networks with explicit gradients.

The project needs score vectors for every discrete action.  An explicit
one-hidden-layer MLP keeps that operation transparent and avoids retaining
autodiff graphs between streaming updates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _orthogonal(rng: np.random.Generator, rows: int, cols: int, gain: float) -> Array:
    matrix = rng.normal(size=(rows, cols))
    q, r = np.linalg.qr(matrix if rows >= cols else matrix.T)
    q = q if rows >= cols else q.T
    q *= np.sign(np.diag(r))[: q.shape[1]] if rows >= cols else np.sign(np.diag(r))[:, None]
    return gain * q[:rows, :cols]


@dataclass
class MLP:
    """A one-hidden-layer tanh MLP stored as one flat parameter vector."""

    input_dim: int
    hidden_dim: int
    output_dim: int
    params: Array

    @classmethod
    def initialize(
        cls,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        rng: np.random.Generator,
        output_gain: float,
        hidden_gain: float = np.sqrt(2.0),
    ) -> "MLP":
        w1 = _orthogonal(rng, input_dim, hidden_dim, hidden_gain)
        b1 = np.zeros(hidden_dim)
        w2 = _orthogonal(rng, hidden_dim, output_dim, output_gain)
        b2 = np.zeros(output_dim)
        return cls(input_dim, hidden_dim, output_dim, np.concatenate([w1.ravel(), b1, w2.ravel(), b2]))

    @property
    def size(self) -> int:
        return self.params.size

    def _views(self) -> tuple[Array, Array, Array, Array]:
        i, h, o = self.input_dim, self.hidden_dim, self.output_dim
        n1 = i * h
        w1 = self.params[:n1].reshape(i, h)
        b1 = self.params[n1 : n1 + h]
        n2 = n1 + h + h * o
        w2 = self.params[n1 + h : n2].reshape(h, o)
        b2 = self.params[n2 : n2 + o]
        return w1, b1, w2, b2

    def forward(self, x: Array) -> tuple[Array, Array]:
        w1, b1, w2, b2 = self._views()
        hidden = np.tanh(x @ w1 + b1)
        return hidden @ w2 + b2, hidden

    def gradient_from_output(self, x: Array, output_gradient: Array) -> Array:
        _, hidden = self.forward(x)
        w1, _, w2, _ = self._views()
        grad_w2 = np.outer(hidden, output_gradient)
        grad_b2 = output_gradient
        hidden_gradient = (w2 @ output_gradient) * (1.0 - hidden * hidden)
        grad_w1 = np.outer(x, hidden_gradient)
        grad_b1 = hidden_gradient
        return np.concatenate([grad_w1.ravel(), grad_b1, grad_w2.ravel(), grad_b2])

    def add_(self, update: Array) -> None:
        if update.shape != self.params.shape or not np.all(np.isfinite(update)):
            raise ValueError("invalid parameter update")
        self.params += update


def softmax(logits: Array) -> Array:
    shifted = logits - np.max(logits)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def log_softmax(logits: Array) -> Array:
    """Return normalized log probabilities without flooring small values."""

    shifted = logits - np.max(logits)
    return shifted - np.log(np.exp(shifted).sum())


@dataclass
class CategoricalPolicy:
    network: MLP

    def log_probabilities(self, observation: Array) -> Array:
        logits, _ = self.network.forward(observation)
        return log_softmax(logits)

    def probabilities(self, observation: Array) -> Array:
        logits, _ = self.network.forward(observation)
        return softmax(logits)

    def score(self, observation: Array, action: int) -> Array:
        probabilities = self.probabilities(observation)
        output_gradient = -probabilities
        output_gradient[action] += 1.0
        return self.network.gradient_from_output(observation, output_gradient)

    def all_scores(self, observation: Array) -> tuple[Array, Array]:
        probabilities = self.probabilities(observation)
        scores = []
        for action in range(probabilities.size):
            output_gradient = -probabilities.copy()
            output_gradient[action] += 1.0
            scores.append(self.network.gradient_from_output(observation, output_gradient))
        return probabilities, np.stack(scores)


@dataclass
class ValueFunction:
    network: MLP

    def value(self, observation: Array) -> float:
        output, _ = self.network.forward(observation)
        return float(output[0])

    def gradient(self, observation: Array) -> Array:
        return self.network.gradient_from_output(observation, np.ones(1))


@dataclass
class RunningStandardizer:
    """Past-only Welford observation normalizer."""

    count: int
    mean: Array
    sum_squares: Array
    clip: float = 5.0
    epsilon: float = 1e-8

    @classmethod
    def create(cls, dimension: int, clip: float = 5.0, epsilon: float = 1e-8) -> "RunningStandardizer":
        return cls(0, np.zeros(dimension), np.zeros(dimension), clip, epsilon)

    def transform(self, observation: Array) -> Array:
        if self.count < 2:
            return np.clip(observation, -self.clip, self.clip).astype(np.float64)
        variance = self.sum_squares / (self.count - 1)
        return np.clip((observation - self.mean) / np.sqrt(variance + self.epsilon), -self.clip, self.clip)

    def observe(self, observation: Array) -> None:
        self.count += 1
        delta = observation - self.mean
        self.mean += delta / self.count
        self.sum_squares += delta * (observation - self.mean)
