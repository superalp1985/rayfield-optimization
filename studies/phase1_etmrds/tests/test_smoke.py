from __future__ import annotations

import unittest

import numpy as np

from etmrds import FAMILIES, BudgetedOracle, make_problem
from etmrds.algorithms import ETConfig, run_algorithm


class SmokeTests(unittest.TestCase):
    def test_known_minima(self) -> None:
        for family in FAMILIES:
            for dim in (2, 5, 10):
                problem = make_problem(family, dim, 0)
                # Each family is shifted/rotated; its x0 should not be optimal.
                self.assertGreater(problem.f0, problem.fstar)
                self.assertAlmostEqual(problem.normalized_gap(problem.fstar), 0.0)

    def test_budget_accounting(self) -> None:
        problem = make_problem("quadratic", 5, 0)
        oracle = BudgetedOracle(problem, 25)
        for _ in range(30):
            oracle.evaluate(problem.x0)
        self.assertEqual(oracle.queries, 25)
        self.assertEqual(oracle.overflow_requests, 5)
        self.assertEqual(len(oracle.history), 25)

    def test_every_algorithm_uses_at_most_budget(self) -> None:
        names = [
            "etmrds_surprise",
            "etmrds_periodic",
            "etmrds_never",
            "etmrds_local",
            "cobyqa",
            "cmaes",
        ]
        for name in names:
            problem = make_problem("quadratic", 5, 0)
            oracle = BudgetedOracle(problem, 80)
            run_algorithm(name, oracle, 123, et_config=ETConfig())
            self.assertLessEqual(oracle.queries, 80, name)
            self.assertGreater(oracle.queries, 0, name)
            self.assertTrue(np.isfinite(oracle.best_value), name)


if __name__ == "__main__":
    unittest.main()
