from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .maps import GOAL_X, N_Y, START_Y, TerrainMap

TIMEOUT_PENALTY = 256.0
QUERY_PRICE = 0.01
SCAN_CALL_PRICE = 0.10


@dataclass(frozen=True)
class NavConfig:
    q_budget: int = 232
    h_budget: int = 74
    risk_budget: int = 1
    scan_time: int = 1
    trial_steps: int = 3
    commit_steps: int = 8
    epsilon: float = 0.15
    accept_margin: float = 0.05
    turning_penalty: float = 0.05
    periodic_positions: tuple[int, ...] = (4, 19, 34, 49)
    cone_deg: float = 55.0


class NavigationEnv:
    """Layered black-box terrain with cached deterministic observations."""

    def __init__(self, terrain: TerrainMap, config: NavConfig):
        self.terrain = terrain
        self.cost = terrain.cost
        self.config = config
        self.value, self.oracle_action, self.oracle_cost = terrain.oracle()

        self.x = 0
        self.y = START_Y
        self.time = 0
        self.path: list[tuple[int, int]] = [(0, START_Y)]
        self.spent_path_cost = 0.0

        self.observations: dict[tuple[int, int], float] = {}
        self.query_attempts = 0
        self.cache_hits = 0
        self.scan_calls = 0
        self.failed_trials = 0

    @property
    def achieved_goal(self) -> bool:
        return self.x == GOAL_X

    @property
    def timed_out(self) -> bool:
        return self.time >= self.config.h_budget and not self.achieved_goal

    @property
    def queries_used(self) -> int:
        return len(self.observations)

    @property
    def queries_remaining(self) -> int:
        return self.config.q_budget - self.queries_used

    @property
    def time_remaining(self) -> int:
        return self.config.h_budget - self.time

    @property
    def shortest_remaining_steps(self) -> int:
        return GOAL_X - self.x

    @property
    def time_slack(self) -> int:
        return self.time_remaining - self.shortest_remaining_steps

    def slack_after_scan(self) -> int:
        return self.time_slack - self.config.scan_time

    def observe(self, x: int, y: int, *, scan: bool = False) -> float:
        if not (0 <= x <= GOAL_X and 0 <= y < N_Y):
            raise IndexError((x, y))
        key = (int(x), int(y))
        if scan:
            self.scan_calls += 1
        self.query_attempts += 1
        if key in self.observations:
            self.cache_hits += 1
            return self.observations[key]
        if self.queries_used >= self.config.q_budget:
            raise RuntimeError("query budget exhausted on a new observation")
        value = float(self.cost[key[0], key[1]])
        self.observations[key] = value
        return value

    def observe_if_budget(self, x: int, y: int) -> float | None:
        key = (x, y)
        if key in self.observations:
            return self.observations[key]
        if self.queries_remaining <= 0:
            return None
        return self.observe(x, y)

    def forward(self, delta_y: int) -> float:
        if self.x >= GOAL_X:
            return 0.0
        if self.time >= self.config.h_budget:
            raise RuntimeError("time budget exhausted")
        ny = self.y + int(delta_y)
        if delta_y not in (-1, 0, 1) or not (0 <= ny < N_Y):
            raise ValueError((self.y, delta_y))
        nx = self.x + 1
        entered_cost = self.observe(nx, ny)
        self.x = nx
        self.y = ny
        self.time += 1
        self.path.append((nx, ny))
        self.spent_path_cost += entered_cost
        return entered_cost

    def rollback(self, steps: int) -> float:
        total = 0.0
        if steps <= 0:
            return total
        if len(self.path) <= steps:
            raise RuntimeError("not enough path history to roll back")
        for _ in range(steps):
            if self.time >= self.config.h_budget:
                raise RuntimeError("time exhausted during rollback")
            self.path.pop()
            self.x, self.y = self.path[-1]
            self.time += 1
            back_cost = float(self.cost[self.x, self.y])
            self.spent_path_cost += back_cost
            total += back_cost
        return total

    def spend_scan_time(self) -> None:
        if self.time + self.config.scan_time > self.config.h_budget:
            raise RuntimeError("not enough time for scan")
        self.time += self.config.scan_time

    def result(self) -> dict[str, Any]:
        timeout = not self.achieved_goal
        j_path = float(self.spent_path_cost)
        j_total = (
            j_path
            + QUERY_PRICE * self.queries_used
            + SCAN_CALL_PRICE * self.scan_calls
            + (TIMEOUT_PENALTY if timeout else 0.0)
        )
        return {
            "family": self.terrain.family,
            "map_idx": self.terrain.map_idx,
            "map_seed": self.terrain.seed,
            "x": self.x,
            "y": self.y,
            "time": self.time,
            "queries": self.queries_used,
            "query_attempts": self.query_attempts,
            "cache_hits": self.cache_hits,
            "scan_calls": self.scan_calls,
            "failed_trials": self.failed_trials,
            "path_cost": j_path,
            "j_total": float(j_total),
            "oracle_cost": float(self.oracle_cost),
            "achieved_goal": bool(self.achieved_goal),
            "timeout": bool(timeout),
            "path_gap_normalized": float((j_path - self.oracle_cost) / self.oracle_cost),
            "total_gap_normalized": float((j_total - self.oracle_cost) / self.oracle_cost),
        }

    def clone(self) -> "NavigationEnv":
        other = object.__new__(NavigationEnv)
        other.terrain = self.terrain
        other.cost = self.cost
        other.config = self.config
        other.value = self.value
        other.oracle_action = self.oracle_action
        other.oracle_cost = self.oracle_cost
        other.x = self.x
        other.y = self.y
        other.time = self.time
        other.path = list(self.path)
        other.spent_path_cost = self.spent_path_cost
        other.observations = dict(self.observations)
        other.query_attempts = self.query_attempts
        other.cache_hits = self.cache_hits
        other.scan_calls = self.scan_calls
        other.failed_trials = self.failed_trials
        return other
