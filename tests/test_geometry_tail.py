from __future__ import annotations

import math
import unittest

import numpy as np

from rayfield.geometry import (
    direction_frame,
    frame_statistics,
    gradient_noise_mse,
    monte_carlo_covering_radius,
)
from rayfield.tail import attempts_for_hit_confidence, gain_tail_statistics, hit_probability


class GeometryTailTests(unittest.TestCase):
    def test_orthogonal_antipodal_is_tight_frame(self) -> None:
        rng = np.random.default_rng(0)
        for dim in (2, 5, 10):
            directions = direction_frame(dim, 2 * dim, "orthogonal_antipodal", rng)
            stats = frame_statistics(directions)
            self.assertTrue(stats["full_rank"])
            self.assertAlmostEqual(stats["condition_number"], 1.0, places=10)
            self.assertAlmostEqual(gradient_noise_mse(directions), dim / 2, places=10)

    def test_underdetermined_frame(self) -> None:
        rng = np.random.default_rng(1)
        directions = direction_frame(5, 4, "gaussian", rng)
        stats = frame_statistics(directions)
        self.assertFalse(stats["full_rank"])
        self.assertTrue(math.isinf(gradient_noise_mse(directions)))

    def test_two_dimensional_covering_is_bounded(self) -> None:
        rng = np.random.default_rng(2)
        directions = direction_frame(2, 4, "orthogonal_antipodal", rng)
        coverage = monte_carlo_covering_radius(directions, rng, n_probes=1000)
        self.assertLessEqual(coverage["covering_radius_p95"], math.pi / 4 + 1e-12)
        self.assertGreater(coverage["covering_radius_p95"], 0.6)

    def test_hit_probability_and_thresholds(self) -> None:
        self.assertAlmostEqual(hit_probability(0.05, 10), 1.0 - 0.95**10)
        attempts = attempts_for_hit_confidence(0.05, 0.9)
        self.assertGreaterEqual(hit_probability(0.05, attempts), 0.9)
        self.assertLess(hit_probability(0.05, attempts - 1), 0.9)
        gains = np.array([-5.0, -2.0, 0.0, 1.0, 6.0, 12.0])
        summary = gain_tail_statistics(gains, thresholds=(0.0, 5.0))
        self.assertEqual(summary["by_threshold"]["5"]["hits"], 2)
        self.assertAlmostEqual(summary["by_threshold"]["5"]["conditional_mean_gain"], 9.0)


if __name__ == "__main__":
    unittest.main()
