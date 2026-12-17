from __future__ import annotations

import unittest

import numpy as np

from mrds_r.environment import NavConfig, NavigationEnv
from mrds_r.maps import MAP_FAMILIES, cost_to_go, generate_map, optimal_path
from mrds_r.policies import POLICIES, run_policy


class SmokeTests(unittest.TestCase):
    def test_oracle_and_cost_to_go(self) -> None:
        for family in MAP_FAMILIES:
            terrain = generate_map(family, 0)
            value, action, optimal_cost = terrain.oracle()
            path = optimal_path(action)
            self.assertEqual(len(path), 65)
            self.assertTrue(all(abs(path[i + 1][1] - path[i][1]) <= 1 for i in range(64)))
            self.assertAlmostEqual(
                sum(float(terrain.cost[x, y]) for x, y in path[1:]),
                optimal_cost,
                places=10,
            )
            self.assertAlmostEqual(
                cost_to_go(value, x=0, y=64, delta_sequence=[], costs=terrain.cost),
                optimal_cost,
                places=10,
            )

    def test_observation_cache_and_time(self) -> None:
        terrain = generate_map("S_single", 0)
        env = NavigationEnv(terrain, NavConfig())
        value1 = env.observe(1, 64)
        value2 = env.observe(1, 64)
        self.assertEqual(value1, value2)
        self.assertEqual(env.queries_used, 1)
        self.assertEqual(env.cache_hits, 1)
        env.forward(0)
        self.assertEqual(env.x, 1)
        self.assertEqual(env.time, 1)
        env.rollback(1)
        self.assertEqual(env.x, 0)
        self.assertEqual(env.time, 2)

    def test_all_policies_respect_budgets(self) -> None:
        terrain = generate_map("Y_hidden_fork", 100)
        config = NavConfig()
        for policy in POLICIES:
            result = run_policy(terrain, policy, seed=3, config=config)
            self.assertLessEqual(result["queries"], config.q_budget, policy)
            self.assertLessEqual(result["time"], config.h_budget, policy)
            self.assertLessEqual(result["failed_trials"], config.risk_budget + 1, policy)
            self.assertTrue(np.isfinite(result["j_total"]), policy)


if __name__ == "__main__":
    unittest.main()
