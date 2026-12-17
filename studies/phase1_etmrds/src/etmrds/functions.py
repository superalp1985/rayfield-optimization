from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

FAMILIES = ("quadratic", "narrow_valley", "ackley", "rastrigin")


def _rotation(rng: np.random.Generator, dim: int) -> np.ndarray:
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


@dataclass(frozen=True)
class Problem:
    family: str
    dim: int
    instance_idx: int
    instance_seed: int
    x0: np.ndarray
    f0: float
    fstar: float
    bound: float
    _fn: Callable[[np.ndarray], float]

    @property
    def name(self) -> str:
        return f"{self.family}_d{self.dim}_i{self.instance_idx}"

    def __call__(self, x: np.ndarray) -> float:
        return float(self._fn(np.asarray(x, dtype=float)))

    def gap(self, value: float) -> float:
        return max(0.0, float(value) - self.fstar)

    def normalized_gap(self, value: float) -> float:
        denom = max(self.f0 - self.fstar, 1e-12)
        return self.gap(value) / denom

    def target_value(self, relative_tolerance: float = 0.01) -> float:
        return self.fstar + relative_tolerance * (self.f0 - self.fstar)


def make_problem(family: str, dim: int, instance_idx: int) -> Problem:
    if family not in FAMILIES:
        raise ValueError(f"unknown family: {family}")
    seed_sequence = np.random.SeedSequence(
        [20261217, FAMILIES.index(family), int(dim), int(instance_idx)]
    )
    instance_seed = int(seed_sequence.generate_state(1, dtype=np.uint32)[0])
    rng = np.random.default_rng(seed_sequence)
    q = _rotation(rng, dim)
    center = rng.uniform(-0.8, 0.8, size=dim)
    bound = 8.0

    if family == "quadratic":
        exponents = np.linspace(0.0, 3.5, dim)
        if dim > 1:
            rng.shuffle(exponents)
        eigenvalues = 10.0**exponents

        def raw(x: np.ndarray) -> float:
            z = q.T @ (x - center)
            return float(0.5 * np.mean(eigenvalues * z * z))

        fstar = 0.0
        z0 = rng.standard_normal(dim)
        z0 = z0 / max(np.linalg.norm(z0), 1e-12) * 2.0

    elif family == "narrow_valley":
        z0 = rng.normal(0.0, 0.45, size=dim)

        def raw(x: np.ndarray) -> float:
            z = q.T @ (x - center)
            y = z + 1.0
            return float(
                np.mean(
                    100.0 * (y[1:] - y[:-1] ** 2) ** 2 + (1.0 - y[:-1]) ** 2
                )
            )

        fstar = 0.0

    elif family == "ackley":
        weights = np.exp(rng.uniform(math.log(0.7), math.log(1.5), size=dim))
        scale = rng.uniform(1.0, 2.0)

        def raw(x: np.ndarray) -> float:
            z = q.T @ (x - center)
            u = weights * z / scale
            return float(
                -20.0 * math.exp(-0.2 * math.sqrt(float(np.mean(u * u))))
                - math.exp(float(np.mean(np.cos(2.0 * math.pi * u))))
                + 20.0
                + math.e
            )

        fstar = 0.0
        z0 = rng.standard_normal(dim)
        z0 = z0 / max(np.linalg.norm(z0), 1e-12) * 2.6 * scale

    else:
        weights = np.exp(rng.uniform(math.log(0.55), math.log(1.45), size=dim))

        def raw(x: np.ndarray) -> float:
            z = q.T @ (x - center)
            u = weights * z
            return float(
                np.mean(10.0 + u * u - 10.0 * np.cos(2.0 * math.pi * u))
            )

        fstar = 0.0
        z0 = rng.standard_normal(dim)
        z0 = z0 / max(np.linalg.norm(z0), 1e-12) * 1.8

    x0 = center + q @ z0
    x0 = np.clip(x0, -0.9 * bound, 0.9 * bound)
    f0 = raw(x0)
    if f0 - fstar < 1e-8:
        raise RuntimeError(f"degenerate initial point for {family} d={dim} i={instance_idx}")

    return Problem(
        family=family,
        dim=dim,
        instance_idx=instance_idx,
        instance_seed=instance_seed,
        x0=x0,
        f0=float(f0),
        fstar=float(fstar),
        bound=bound,
        _fn=raw,
    )


def instance_specs(instances_per_cell: int = 10) -> list[tuple[str, int, int]]:
    return [
        (family, dim, idx)
        for family in FAMILIES
        for dim in (2, 5, 10)
        for idx in range(instances_per_cell)
    ]
