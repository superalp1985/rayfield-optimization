from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .functions import Problem


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class QueryRecord:
    step: int
    value: float
    vector_norm: float
    elapsed: float


class BudgetedOracle:
    """Counts every objective call, including repeats and failed trials."""

    def __init__(self, problem: Problem, budget: int, raise_on_exhaustion: bool = False):
        self.problem = problem
        self.budget = int(budget)
        self.raise_on_exhaustion = bool(raise_on_exhaustion)
        self.queries = 0
        self.overflow_requests = 0
        self.best_value = float("inf")
        self.best_x: np.ndarray | None = None
        self.initial_x = problem.x0.copy()
        self.history: list[QueryRecord] = []
        self.started = time.perf_counter()

    @property
    def remaining(self) -> int:
        return self.budget - self.queries

    def evaluate(self, x: np.ndarray) -> float:
        if self.queries >= self.budget:
            self.overflow_requests += 1
            if self.raise_on_exhaustion:
                raise BudgetExhausted
            return self.best_value
        x_arr = np.asarray(x, dtype=float)
        value = self.problem(x_arr)
        self.queries += 1
        if value < self.best_value:
            self.best_value = float(value)
            self.best_x = x_arr.copy()
        self.history.append(
            QueryRecord(
                step=self.queries,
                value=float(value),
                vector_norm=float(np.linalg.norm(x_arr)),
                elapsed=time.perf_counter() - self.started,
            )
        )
        return float(value)
