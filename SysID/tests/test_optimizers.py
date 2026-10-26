"""Optimizer checks use analytic residuals, never physics engines."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from optimizers import optimize


class OptimizerTests(unittest.TestCase):
    def test_shared_bounded_objective(self):
        target = np.array([1.2, 0.4])
        for method, tolerance, budget in (("least_squares", 1e-6, 180), ("cem", 0.01, 180), ("differential_evolution", 0.02, 180), ("bo", 0.05, 40), ("cma_es", 0.02, 180)):
            with self.subTest(method=method):
                calls = []

                def residual(x):
                    calls.append(x.copy())
                    return np.array([x[0] - target[0], 3 * (x[1] - target[1]),
                                     x.sum() - target.sum()])

                result = optimize(
                    residual, [0.7, 0.15], ([0.4, 0.05], [2.0, 1.0]),
                    {"optimizer": method, "max_evaluations": budget, "seed": 2},
                )
                np.testing.assert_allclose(result.x, target, atol=tolerance)
                self.assertLessEqual(len(calls), budget)
                self.assertEqual(result.nfev, len(calls))
                for x in calls:
                    self.assertTrue(np.all(x >= [0.4, 0.05]))
                    self.assertTrue(np.all(x <= [2.0, 1.0]))
                self.assertAlmostEqual(result.cost, .5 * float(result.fun @ result.fun))

    def test_sampling_budget_counts_candidates(self):
        for method in ("cem", "differential_evolution", "bo", "cma_es"):
            for budget in (1, 2, 5):
                calls = []
                def residual(x):
                    calls.append(x.copy())
                    return x - [.8, .6]
                result = optimize(
                    residual, [.1, .2], ([0., 0.], [1., 1.]),
                    {"optimizer": method, "max_evaluations": budget},
                )
                self.assertEqual(result.nfev, budget)
                self.assertEqual(len(calls), budget)
                self.assertFalse(result.success)
                costs = [np.sum((x - [.8, .6]) ** 2) for x in calls]
                self.assertAlmostEqual(2 * result.cost, min(costs))

    def test_least_squares_counts_extra_derivative_calls(self):
        calls = []
        def residual(x):
            calls.append(x.copy())
            return x - [.8, .6]
        result = optimize(
            residual, [.1, .2], ([0., 0.], [1., 1.]),
            {"optimizer": "least_squares", "max_evaluations": 1},
        )
        self.assertGreater(len(calls), 1)
        self.assertEqual(result.nfev, len(calls))
        self.assertFalse(result.success)

    def test_least_squares_preserves_accepted_result(self):
        def solver(fun, initial, **kwargs):
            fun(np.array([.5]))  # A lower-cost derivative probe, not an accepted step.
            accepted = np.array([.3])
            errors = fun(accepted)
            return OptimizeResult(
                x=accepted, fun=errors, cost=.5 * float(errors @ errors),
                success=True, message="Accepted endpoint", optimality=.2,
            )
        with patch("optimizers.least_squares", side_effect=solver):
            result = optimize(
                lambda x: x - .5, [.1], ([0.], [1.]),
                {"optimizer": "least_squares"},
            )
        np.testing.assert_array_equal(result.x, [.3])
        np.testing.assert_allclose(result.fun, [-.2])
        self.assertAlmostEqual(result.cost, .02)
        self.assertEqual(result.message, "Accepted endpoint")
        self.assertEqual(result.optimality, .2)
        self.assertEqual(result.history_cost.min(), 0)
        self.assertEqual(result.history_x.shape, (result.nfev, 1))

    def test_sampling_reproducible_and_single_parameter(self):
        for method in ("cem", "differential_evolution", "bo", "cma_es"):
            def run():
                return optimize(
                    lambda x: np.array([x[0] - .75]),
                    [.15], ([.05], [1.]),
                    {"optimizer": method, "seed": 42, "max_evaluations": 25 if method == "bo" else 100},
                )
            first, second = run(), run()
            np.testing.assert_array_equal(first.x, second.x)
            self.assertEqual(first.nfev, second.nfev)
            self.assertAlmostEqual(first.x[0], .75, delta=.005)

    def test_boundary_optimum_keeps_best_candidate(self):
        for method in ("least_squares", "cem", "differential_evolution", "bo", "cma_es"):
            with self.subTest(method=method):
                result = optimize(
                    lambda x: x - 2, [0.0], ([0.], [1.]),
                    {"optimizer": method, "max_evaluations": 40 if method == "bo" else 150},
                )
                self.assertGreater(result.x[0], .99)
                self.assertLessEqual(result.x[0], 1.)

    def test_invalid_residual_rejected(self):
        for errors in (np.array([]), np.array([np.nan])):
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                optimize(lambda _: errors, [.2], ([0.], [1.]), {})



if __name__ == "__main__":
    unittest.main()
