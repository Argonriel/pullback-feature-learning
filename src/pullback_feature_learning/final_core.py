"""CPU automatic-differentiation implementation of the final model.

Two residual blocks have coefficient one and a fixed unit readout (1,1)/sqrt(2).
The logistic objective is a MEAN, whereas both pullback Gram matrices are SUMS.
Parameter packing matches the historical implementation, which is left intact.
"""

from __future__ import annotations

import math

import torch
from torch.func import grad, jacrev, vmap

from .core import PARAMETER_COUNT, initialize_parameters

INV_SQRT_TWO = 1.0 / math.sqrt(2.0)
METHODS = ("gd", "rpb", "opb")


def initialize(seed: int) -> torch.Tensor:
    """Use the original independent Gaussian initialization in CPU float64."""
    return torch.from_numpy(initialize_parameters(seed)).clone()


def _representation(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    h = x
    for offset in (0, 40):
        a = theta[offset:offset + 16].reshape(8, 2)
        b = theta[offset + 16:offset + 32].reshape(2, 8)
        bias = theta[offset + 32:offset + 40]
        h = h + torch.tanh(h @ a.T + bias) @ b.T
    return h


def _validate(theta: torch.Tensor, x: torch.Tensor) -> None:
    if theta.shape != (PARAMETER_COUNT,) or x.ndim != 2 or x.shape[1] != 2 or not len(x):
        raise ValueError("Expected 80 parameters and nonempty (n,2) inputs.")
    if theta.dtype != torch.float64 or x.dtype != torch.float64:
        raise ValueError("final experiments require float64 tensors.")
    if theta.device.type != "cpu" or x.device.type != "cpu":
        raise ValueError("final experiments require CPU tensors.")


def representation(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return sample-major two-dimensional final features."""
    _validate(theta, x)
    return _representation(theta, x)


def scores(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return representation(theta, x).sum(dim=-1) * INV_SQRT_TWO


def loss(theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Stable mean logistic loss for labels in {-1,+1}."""
    return torch.nn.functional.softplus(-y * scores(theta, x)).mean()


def _single_representation_aux(theta, x):
    z = _representation(theta, x)
    return z, z


def _single_output_aux(theta, x):
    s = _representation(theta, x).sum() * INV_SQRT_TWO
    return s, s


# Reverse mode acts on only two outputs (or one score) per sample. vmap batches
# samples without constructing the much larger full batch reverse-mode basis.
_representation_jacobian_aux = vmap(jacrev(_single_representation_aux, has_aux=True), in_dims=(None, 0))
_output_jacobian_aux = vmap(jacrev(_single_output_aux, has_aux=True), in_dims=(None, 0))
_loss_gradient = grad(loss)


def jacobian(theta: torch.Tensor, x: torch.Tensor, space: str = "representation") -> torch.Tensor:
    """Return J_R (2n,80) or J_f (n,80), computed by automatic differentiation."""
    _validate(theta, x)
    if space == "representation":
        jac, _ = _representation_jacobian_aux(theta, x)
        return jac.reshape(2 * len(x), PARAMETER_COUNT).detach()
    if space == "output":
        jac, _ = _output_jacobian_aux(theta, x)
        return jac.detach()
    raise ValueError("space must be 'representation' or 'output'.")


def parameter_gradient(theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Reverse-mode scalar loss derivative; no full Jacobian is built."""
    return _loss_gradient(theta, x, y).detach()


def direction(theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
              method: str = "gd", damping: float = 0.1) -> torch.Tensor:
    """Return an unscaled detached descent direction, without explicit inversion."""
    _validate(theta, x)
    if y.shape != (len(x),) or y.dtype != torch.float64 or y.device.type != "cpu":
        raise ValueError("Expected one float64 CPU label per sample.")
    if method == "gd":
        return -parameter_gradient(theta, x, y)
    if method not in ("rpb", "opb"):
        raise ValueError("method must be 'gd', 'rpb', or 'opb'.")
    if not math.isfinite(damping) or damping <= 0:
        raise ValueError("Damping must be finite and positive.")
    if method == "rpb":
        jac, z = _representation_jacobian_aux(theta, x)
        score = z.sum(dim=-1) * INV_SQRT_TWO
        gf = -y * torch.sigmoid(-y * score) / len(y)
        g = (gf[:, None].expand(-1, 2) * INV_SQRT_TWO).reshape(-1)
        jac = jac.reshape(2 * len(x), PARAMETER_COUNT)
    else:
        jac, score = _output_jacobian_aux(theta, x)
        g = -y * torch.sigmoid(-y * score) / len(y)
    gradient = jac.T @ g
    gram = jac.T @ jac
    gram.diagonal().add_(damping)
    chol = torch.linalg.cholesky(gram)
    return torch.cholesky_solve(-gradient[:, None], chol).reshape(-1).detach()
