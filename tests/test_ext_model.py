"""Checks for the width/dimension-generalized model used by the follow-up experiments."""

import unittest

import numpy as np
import torch

from pullback_feature_learning import final_core as core
from pullback_feature_learning.data import two_moons
from pullback_feature_learning.ext_analysis import complement_basis, linear_cka, spectrum_summary
from pullback_feature_learning.ext_model import METHODS, Model
from pullback_feature_learning.probes import evaluate_probe, fit_probe


class ExtModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        x, y = two_moons(18, 0.15, 11501)
        cls.x, cls.y = torch.from_numpy(x), torch.from_numpy(y)

    def test_reference_architecture_matches_final_core(self):
        model = Model(8, 2)
        self.assertEqual(model.parameters, 80)
        theta = model.initialize(1523)
        torch.testing.assert_close(theta, core.initialize(1523), rtol=0, atol=0)
        torch.testing.assert_close(model.representation(theta, self.x), core.representation(theta, self.x),
                                   rtol=1e-14, atol=1e-14)
        for space in ("representation", "output"):
            torch.testing.assert_close(model.jacobian(theta, self.x, space), core.jacobian(theta, self.x, space),
                                       rtol=1e-12, atol=1e-13)
        for method in METHODS:
            torch.testing.assert_close(model.direction(theta, self.x, self.y, method, 0.1),
                                       core.direction(theta, self.x, self.y, method, 0.1),
                                       rtol=1e-9, atol=1e-11)

    def test_initial_scores_do_not_depend_on_rep_dim(self):
        # B is small but nonzero, so compare the input lift, which fixes the initial score map.
        for d in (2, 4, 8):
            model = Model(8, d)
            lifted = self.x @ model.lift.T
            torch.testing.assert_close(lifted @ model.readout, self.x.sum(1) / np.sqrt(2), rtol=1e-13, atol=1e-13)
            torch.testing.assert_close(torch.linalg.vector_norm(lifted, dim=1),
                                       torch.linalg.vector_norm(self.x, dim=1), rtol=1e-13, atol=1e-13)

    def test_jacobian_finite_difference_and_chain_rule(self):
        rng = np.random.default_rng(3)
        for width, d in ((4, 2), (16, 2), (8, 4)):
            with self.subTest(width=width, d=d):
                model = Model(width, d)
                theta = model.initialize(7)
                theta = theta + 0.05 * torch.from_numpy(rng.normal(size=model.parameters))
                v = torch.from_numpy(rng.normal(size=model.parameters))
                v /= torch.linalg.vector_norm(v)
                eps = 1e-5
                fd = (model.representation(theta + eps * v, self.x)
                      - model.representation(theta - eps * v, self.x)).reshape(-1) / (2 * eps)
                jr = model.jacobian(theta, self.x)
                torch.testing.assert_close(fd, jr @ v, rtol=1e-7, atol=1e-9)
                jf = model.jacobian(theta, self.x, "output")
                torch.testing.assert_close(jf, jr.reshape(len(self.x), d, -1).transpose(1, 2) @ model.readout,
                                           rtol=1e-12, atol=1e-13)
                score = model.scores(theta, self.x)
                gf = -self.y * torch.sigmoid(-self.y * score) / len(self.y)
                torch.testing.assert_close(model.gradient(theta, self.x, self.y), jf.T @ gf, rtol=1e-10, atol=1e-13)

    def test_primal_and_kernel_solves_agree(self):
        for width, d in ((4, 2), (32, 2), (8, 8)):
            model = Model(width, d)
            theta = model.initialize(11)
            for method in ("rpb", "opb"):
                with self.subTest(width=width, d=d, method=method):
                    primal = model.direction(theta, self.x, self.y, method, 0.1, "primal")
                    kernel = model.direction(theta, self.x, self.y, method, 0.1, "kernel")
                    torch.testing.assert_close(primal, kernel, rtol=1e-8, atol=1e-11)
                    new, parts = model.timed_step(theta, self.x, self.y, method, 0.5, 0.1, "kernel")
                    torch.testing.assert_close(new, theta + 0.5 * primal, rtol=1e-8, atol=1e-11)
                    self.assertEqual(set(parts), {"derivative", "system", "solve", "update"})

    def test_descent_for_every_shape(self):
        for width, d in ((4, 2), (64, 2), (8, 8)):
            model = Model(width, d)
            theta = model.initialize(5)
            gradient = model.gradient(theta, self.x, self.y)
            before = model.loss(theta, self.x, self.y).item()
            for method in METHODS:
                with self.subTest(width=width, d=d, method=method):
                    u = model.direction(theta, self.x, self.y, method, 0.1)
                    self.assertLess(torch.dot(gradient, u).item(), 0)
                    self.assertLess(model.loss(theta + 1e-3 * u, self.x, self.y).item(), before)


class ExtAnalysisTests(unittest.TestCase):
    def test_complement_basis(self):
        for d in (2, 3, 8):
            w = np.ones(d) / np.sqrt(d)
            q = complement_basis(w)
            self.assertEqual(q.shape, (d, d - 1))
            np.testing.assert_allclose(q.T @ q, np.eye(d - 1), atol=1e-12)
            np.testing.assert_allclose(q.T @ w, 0, atol=1e-12)
        np.testing.assert_allclose(complement_basis(np.ones(2) / np.sqrt(2))[:, 0], [1 / np.sqrt(2), -1 / np.sqrt(2)])

    def test_cka_invariances(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(50, 3))
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        self.assertAlmostEqual(linear_cka(a, 2.5 * a @ rotation + 1.0), 1.0, places=12)
        self.assertLess(linear_cka(a, rng.normal(size=(50, 3))), 0.5)

    def test_spectrum_summary(self):
        j = np.diag([3.0, 1.0, 0.1])
        g = np.array([1.0, 0.0, 0.0])
        row, sigma = spectrum_summary(j, g, [0.5], {"rpb": 1.0})
        np.testing.assert_allclose(sigma, [3.0, 1.0, 0.1])
        self.assertEqual(row["rank"], 3)
        self.assertEqual(row["n_sigma2_above_0.5"], 2)
        self.assertAlmostEqual(row["pb_dof_rpb"], 9 / 10 + 1 / 2 + 0.01 / 1.01)
        self.assertAlmostEqual(row["gradient_top5_fraction"], 1.0)

    def test_probe_accepts_higher_dimensions(self):
        rng = np.random.default_rng(1)
        y = np.repeat([-1.0, 1.0], 40)
        z = rng.normal(size=(80, 5)) + y[:, None] * np.array([2.0, 0, 0, 0, 0])
        solver = {"max_iterations": 100, "gradient_tolerance": 1e-9, "armijo": 1e-4,
                  "max_backtracking": 40, "scale_floor": 1e-12}
        model = fit_probe(z, y, 1e-3, solver)
        self.assertEqual(model["status"], "completed")
        self.assertEqual(len(model["coef"]), 5)
        self.assertGreater(evaluate_probe(model, z, y)["accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
