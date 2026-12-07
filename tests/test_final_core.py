"""Independent numerical checks of final's three optimization methods."""

import unittest

import numpy as np
import torch

from pullback_feature_learning import final_core as core
from pullback_feature_learning.data import two_moons


class FinalCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.theta = core.initialize(1523)
        x, y = two_moons(18, 0.15, 11501)
        cls.x, cls.y = torch.from_numpy(x), torch.from_numpy(y)

    def test_model_and_fixed_readout(self):
        t = self.theta.numpy()
        h = self.x.numpy().copy()
        for k in (0, 40):
            a, b, bias = t[k:k+16].reshape(8, 2), t[k+16:k+32].reshape(2, 8), t[k+32:k+40]
            h = h + np.tanh(h @ a.T + bias) @ b.T
        np.testing.assert_allclose(core.representation(self.theta, self.x).numpy(), h, atol=1e-14)
        expected = np.logaddexp(0, -self.y.numpy() * h.sum(1) / np.sqrt(2)).mean()
        self.assertAlmostEqual(core.loss(self.theta, self.x, self.y).item(), expected, places=14)

    def test_directional_finite_difference_and_first_order_rate(self):
        rng = np.random.default_rng(9901)
        v = torch.from_numpy(rng.normal(size=80))
        v = v / torch.linalg.vector_norm(v)
        jac = core.jacobian(self.theta, self.x)
        eps = 1e-5
        fd = (core.representation(self.theta + eps * v, self.x) - core.representation(self.theta - eps * v, self.x)).reshape(-1) / (2 * eps)
        torch.testing.assert_close(fd, jac @ v, rtol=1e-7, atol=1e-9)
        z = core.representation(self.theta, self.x).reshape(-1)
        errors = []
        for eps in (1e-2, 5e-3, 2.5e-3):
            error = core.representation(self.theta + eps * v, self.x).reshape(-1) - z - eps * (jac @ v)
            errors.append(torch.linalg.vector_norm(error).item())
        self.assertGreater(errors[0] / errors[1], 3.8)
        self.assertGreater(errors[1] / errors[2], 3.8)

    def test_projection_chain_rule_and_metric_difference(self):
        jr = core.jacobian(self.theta, self.x)
        jf = core.jacobian(self.theta, self.x, "output")
        j1, j2 = jr[0::2], jr[1::2]
        torch.testing.assert_close(jf, (j1+j2) / np.sqrt(2), rtol=1e-12, atol=1e-13)
        score = core.scores(self.theta, self.x)
        gf = -self.y * torch.sigmoid(-self.y * score) / len(self.y)
        gr = (gf[:, None].expand(-1, 2) / np.sqrt(2)).reshape(-1)
        gradient = core.parameter_gradient(self.theta, self.x, self.y)
        torch.testing.assert_close(gradient, jf.T @ gf, rtol=1e-11, atol=1e-13)
        torch.testing.assert_close(gradient, jr.T @ gr, rtol=1e-11, atol=1e-13)
        diff = jr.T @ jr - jf.T @ jf
        expected = 0.5 * (j1-j2).T @ (j1-j2)
        torch.testing.assert_close(diff, expected, rtol=1e-10, atol=1e-12)
        self.assertGreater(torch.linalg.eigvalsh(diff).min().item(), -1e-10)

    def test_normal_equations_descent_and_finite_updates(self):
        gradient = core.parameter_gradient(self.theta, self.x, self.y)
        before = core.loss(self.theta, self.x, self.y).item()
        for method in core.METHODS:
            with self.subTest(method=method):
                u = core.direction(self.theta, self.x, self.y, method, 0.1)
                self.assertFalse(u.requires_grad)
                self.assertTrue(torch.isfinite(u).all().item())
                self.assertLess(torch.dot(gradient, u).item(), 0)
                self.assertLess(core.loss(self.theta + 1e-3*u, self.x, self.y).item(), before)
                if method != "gd":
                    space = "representation" if method == "rpb" else "output"
                    j = core.jacobian(self.theta, self.x, space)
                    h = j.T @ j + 0.1 * torch.eye(80, dtype=torch.float64)
                    torch.testing.assert_close(h @ u, -gradient, rtol=1e-10, atol=1e-12)
                else:
                    torch.testing.assert_close(u, -gradient)

    def test_invalid_damping_and_method(self):
        for damping in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                core.direction(self.theta, self.x, self.y, "rpb", damping)
        with self.assertRaises(ValueError):
            core.direction(self.theta, self.x, self.y, "unknown")


if __name__ == "__main__":
    unittest.main()
