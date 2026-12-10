"""Width- and dimension-generalized model for the follow-up experiments.

The final experiment fixes hidden width m=8 and representation dimension d=2.
This module keeps the same two residual blocks, logistic objective, fixed unit
readout, sum-form Gram matrices and Cholesky solves, but lets m and d vary:

    h0 = E x,   h_{l+1} = h_l + B_l tanh(A_l h_l + b_l),   s = w^T h_2,

with A_l in R^{m x d}, B_l in R^{d x m}, b_l in R^m, so P = 2 m (2 d + 1).
The readout is w = 1_d / sqrt(d). E in R^{d x 2} has orthonormal columns and
maps the baseline readout (1,1)/sqrt(2) to w and (1,-1)/sqrt(2) to a unit
vector orthogonal to w, so every d starts from the same input scores. For
(m, d) = (8, 2), E = I and parameters, initialization, directions and
Jacobians coincide with ``final_core`` (checked in tests).

Initialization keeps the baseline scales: A entries N(0, 1/2), so
pre-activations have the baseline variance for every d because ||E x|| = ||x||,
and B entries N(0, 0.01/m). Biases are zero.

Pullback directions can be solved in parameter space ("primal": the P x P
system (J^T J + lambda I) u = -J^T g) or in sample space ("kernel": the
push-through identity u = -J^T (J J^T + lambda I)^{-1} g, a (n d) x (n d) or
n x n system). Both give the same direction in exact arithmetic; their costs
differ once P exceeds the number of Jacobian rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch
from torch.func import grad, jacrev, vmap

METHODS = ("gd", "rpb", "opb")
SOLVERS = ("primal", "kernel")


def _lift(d: int) -> np.ndarray:
    if d < 2:
        raise ValueError("The representation dimension must be at least 2.")
    w = np.ones(d) / math.sqrt(d)
    v = np.zeros(d)
    v[0], v[1] = 1 / math.sqrt(2), -1 / math.sqrt(2)
    w2 = np.array([1.0, 1.0]) / math.sqrt(2)
    v2 = np.array([1.0, -1.0]) / math.sqrt(2)
    return np.outer(w, w2) + np.outer(v, v2)


@dataclass
class Model:
    width: int = 8
    rep_dim: int = 2
    blocks: int = 2
    lift: torch.Tensor = field(init=False, repr=False)
    readout: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        if self.width < 1 or self.blocks < 1:
            raise ValueError("Width and block count must be positive.")
        self.lift = torch.from_numpy(_lift(self.rep_dim))
        self.readout = torch.full((self.rep_dim,), 1 / math.sqrt(self.rep_dim), dtype=torch.float64)
        m, d = self.width, self.rep_dim
        self.block_size = 2 * m * d + m
        self._rep_jac = vmap(jacrev(self._single_rep_aux, has_aux=True), in_dims=(None, 0))
        self._out_jac = vmap(jacrev(self._single_out_aux, has_aux=True), in_dims=(None, 0))
        self._grad = grad(self.loss)

    @property
    def parameters(self) -> int:
        return self.blocks * self.block_size

    @property
    def label(self) -> str:
        return f"m{self.width}_d{self.rep_dim}"

    # ---- parameters -----------------------------------------------------
    def initialize(self, seed: int) -> torch.Tensor:
        """Baseline initialization order: A, B, bias per block from one generator."""
        rng = np.random.default_rng(seed)
        m, d = self.width, self.rep_dim
        parts = []
        for _ in range(self.blocks):
            parts.extend((rng.normal(0, 1 / math.sqrt(2), (m, d)).ravel(),
                          rng.normal(0, 0.1 / math.sqrt(m), (d, m)).ravel(),
                          np.zeros(m)))
        return torch.from_numpy(np.concatenate(parts).astype(np.float64))

    def unpack(self, theta):
        m, d = self.width, self.rep_dim
        for block in range(self.blocks):
            o = block * self.block_size
            yield (theta[o:o + m * d].reshape(m, d),
                   theta[o + m * d:o + 2 * m * d].reshape(d, m),
                   theta[o + 2 * m * d:o + self.block_size])

    # ---- forward --------------------------------------------------------
    def _forward(self, theta, x):
        h = x @ self.lift.T
        for a, b, bias in self.unpack(theta):
            h = h + torch.tanh(h @ a.T + bias) @ b.T
        return h

    def representation(self, theta, x):
        if theta.shape != (self.parameters,) or x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"Expected {self.parameters} parameters and (n,2) inputs.")
        return self._forward(theta, x)

    def scores(self, theta, x):
        return self.representation(theta, x) @ self.readout

    def loss(self, theta, x, y):
        return torch.nn.functional.softplus(-y * self.scores(theta, x)).mean()

    # ---- derivatives ----------------------------------------------------
    def _single_rep_aux(self, theta, x):
        z = self._forward(theta, x[None])[0]
        return z, z

    def _single_out_aux(self, theta, x):
        s = self._forward(theta, x[None])[0] @ self.readout
        return s, s

    def jacobian(self, theta, x, space="representation"):
        """J_R ((n d) x P, sample-major) or J_f (n x P)."""
        if space == "representation":
            jac, _ = self._rep_jac(theta, x)
            return jac.reshape(len(x) * self.rep_dim, self.parameters).detach()
        if space == "output":
            jac, _ = self._out_jac(theta, x)
            return jac.detach()
        raise ValueError("space must be 'representation' or 'output'.")

    def gradient(self, theta, x, y):
        return self._grad(theta, x, y).detach()

    def _jacobian_and_target(self, theta, x, y, method):
        if method == "rpb":
            jac, z = self._rep_jac(theta, x)
            score = z @ self.readout
            gf = -y * torch.sigmoid(-y * score) / len(y)
            g = (gf[:, None] * self.readout[None, :]).reshape(-1)
            return jac.reshape(len(x) * self.rep_dim, self.parameters), g
        if method == "opb":
            jac, score = self._out_jac(theta, x)
            return jac, -y * torch.sigmoid(-y * score) / len(y)
        raise ValueError("method must be 'gd', 'rpb', or 'opb'.")

    @staticmethod
    def _solve(jac, g, damping, solver):
        if solver == "primal":
            gram = jac.T @ jac
            gram.diagonal().add_(damping)
            rhs = -(jac.T @ g)
            return torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(gram)).reshape(-1)
        if solver == "kernel":
            kernel = jac @ jac.T
            kernel.diagonal().add_(damping)
            alpha = torch.cholesky_solve(-g[:, None], torch.linalg.cholesky(kernel)).reshape(-1)
            return jac.T @ alpha
        raise ValueError("solver must be 'primal' or 'kernel'.")

    def direction(self, theta, x, y, method="gd", damping=0.1, solver="primal"):
        """Unscaled detached descent direction without explicit inversion."""
        if method == "gd":
            return -self.gradient(theta, x, y)
        if not math.isfinite(damping) or damping <= 0:
            raise ValueError("Damping must be finite and positive.")
        jac, g = self._jacobian_and_target(theta, x, y, method)
        return self._solve(jac, g, damping, solver).detach()

    def timed_step(self, theta, x, y, method, learning_rate, damping=0.1, solver="primal"):
        """One update with a per-component wall-clock breakdown (seconds).

        Components: ``derivative`` (GD reverse-mode gradient, or the batched
        reverse-mode Jacobian with its forward pass for PB), ``system`` (Gram or
        kernel matrix and right-hand side), ``solve`` (Cholesky factorization,
        triangular solves and, for the kernel form, the final J^T product), and
        ``update`` (scaling and parameter addition).
        """
        times = {"derivative": 0.0, "system": 0.0, "solve": 0.0, "update": 0.0}
        t0 = perf_counter()
        if method == "gd":
            step = -self.gradient(theta, x, y)
            t1 = perf_counter()
            times["derivative"] = t1 - t0
        else:
            jac, g = self._jacobian_and_target(theta, x, y, method)
            jac = jac.detach()
            t1 = perf_counter()
            times["derivative"] = t1 - t0
            if solver == "primal":
                matrix = jac.T @ jac
                matrix.diagonal().add_(damping)
                rhs = -(jac.T @ g)
            else:
                matrix = jac @ jac.T
                matrix.diagonal().add_(damping)
                rhs = -g
            t2 = perf_counter()
            times["system"] = t2 - t1
            sol = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(matrix)).reshape(-1)
            step = sol if solver == "primal" else jac.T @ sol
            t1 = perf_counter()
            times["solve"] = t1 - t2
        new_theta = (theta + learning_rate * step).detach()
        times["update"] = perf_counter() - t1
        return new_theta, times
