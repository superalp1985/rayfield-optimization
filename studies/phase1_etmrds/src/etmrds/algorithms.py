from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import cma
import numpy as np
from scipy.optimize import minimize

from .oracle import BudgetedOracle


@dataclass(frozen=True)
class ETConfig:
    radii_full: tuple[float, ...] = (0.5, 1.0, 2.0)
    radii_near: tuple[float, ...] = (0.25, 0.5)
    radius_initial: float = 0.75
    radius_min: float = 1e-4
    radius_max: float = 2.0
    radius_expand: float = 1.25
    radius_shrink: float = 0.5
    period: int = 4
    residual_threshold: float = 0.8
    consecutive_triggers: int = 2
    minimum_refresh_interval: int = 2
    rbf_points: int = 64
    rbf_ridge: float = 1e-6
    rbf_bandwidth_scale: float = 1.5
    rbf_mean_points: int = 16


def _directions(rng: np.random.Generator, dim: int, n_dirs: int) -> np.ndarray:
    if dim == 2:
        offset = float(rng.uniform(0.0, 2.0 * math.pi))
        angles = offset + np.arange(n_dirs) * (2.0 * math.pi / n_dirs)
        return np.column_stack((np.cos(angles), np.sin(angles)))
    if n_dirs != 2 * dim:
        raise ValueError("orthogonal antipodal design requires n_dirs == 2 * dim")
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    return np.vstack((q.T, -q.T))


class LocalRBF:
    def __init__(
        self,
        points: np.ndarray,
        values: np.ndarray,
        center: np.ndarray,
        radius: float,
        *,
        max_points: int = 64,
        ridge: float = 1e-6,
        bandwidth_scale: float = 1.5,
        mean_points: int = 16,
    ):
        points = np.asarray(points, dtype=float)
        values = np.asarray(values, dtype=float)
        dist_center = np.linalg.norm(points - center, axis=1)
        order = np.argsort(dist_center)
        take = order[: min(max_points, len(order))]
        self.points = points[take]
        self.values = values[take]
        self.center = np.asarray(center, dtype=float)
        self.radius = max(float(radius), 1e-8)
        self.bandwidth = max(self.radius * bandwidth_scale, 1e-5)

        mean_take = take[: min(mean_points, len(take))]
        self.mean = float(np.mean(values[mean_take]))

        # Gaussian RBF interpolation around a local mean. A ridge keeps the
        # predictor stable when cached points nearly coincide.
        diff = self.points[:, None, :] - self.points[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        kernel = np.exp(-0.5 * d2 / (self.bandwidth**2))
        trace_scale = max(float(np.trace(kernel)) / max(len(kernel), 1), 1.0)
        self._alpha = np.linalg.solve(
            kernel + (ridge * trace_scale + 1e-12) * np.eye(len(kernel)),
            self.values - self.mean,
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        diff = x[:, None, :] - self.points[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        kernel = np.exp(-0.5 * d2 / (self.bandwidth**2))
        return self.mean + kernel @ self._alpha


class Cache:
    def __init__(self) -> None:
        self.points: list[np.ndarray] = []
        self.values: list[float] = []

    def add(self, points: np.ndarray, values: np.ndarray) -> None:
        for x, y in zip(np.asarray(points), np.asarray(values), strict=True):
            self.points.append(np.asarray(x, dtype=float).copy())
            self.values.append(float(y))

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.points), np.asarray(self.values)

    def __len__(self) -> int:
        return len(self.values)


def _profile_points(
    center: np.ndarray,
    directions: np.ndarray,
    ratios: tuple[float, ...],
    radius: float,
    bound: float,
) -> np.ndarray:
    pts = [
        np.clip(center + ratio * radius * direction, -bound, bound)
        for ratio in ratios
        for direction in directions
    ]
    return np.asarray(pts, dtype=float)


def _run_etmrds_policy(
    oracle: BudgetedOracle,
    seed: int,
    config: ETConfig,
    policy: str,
) -> dict[str, Any]:
    problem = oracle.problem
    rng = np.random.default_rng(seed)
    dim = problem.dim
    n_dirs = 8 if dim == 2 else 2 * dim
    directions: np.ndarray | None = None
    radius = config.radius_initial
    cache = Cache()

    x0 = problem.x0.copy()
    f0 = oracle.evaluate(x0)
    cache.add(x0[None, :], np.array([f0]))
    current_x = x0.copy()
    current_f = float(f0)

    stats = {
        "rounds": 0,
        "near_rounds": 0,
        "full_rounds": 0,
        "surprise_triggers": 0,
        "accepted_moves": 0,
        "rejected_moves": 0,
        "cache_moves": 0,
        "skipped_rounds_budget": 0,
        "trigger_z": [],
        "refresh_query_cost": 0,
        "near_query_cost": 0,
    }
    need_full = policy != "local"
    last_refresh_round = -10**9
    consecutive_anomalies = 0
    anomaly_ema: float | None = None

    while oracle.remaining > 0:
        stats["rounds"] += 1
        if policy == "periodic":
            need_full = stats["rounds"] == 1 or (stats["rounds"] - 1) % config.period == 0
        elif policy == "never":
            need_full = stats["rounds"] == 1
        elif policy == "local":
            need_full = False

        if need_full:
            ratios = config.radii_full
            kind = "full"
        else:
            ratios = config.radii_near
            kind = "near"

        # A full refresh reorients the sensing frame. A local-only baseline
        # gets the same fresh frame each round but never pays for far radii.
        if kind == "full" or policy == "local" or directions is None:
            directions = _directions(rng, dim, n_dirs)

        n_batch = len(ratios) * len(directions)
        if oracle.remaining < n_batch:
            stats["skipped_rounds_budget"] += 1
            # Spend the remaining budget on the nearest unsampled directional
            # candidates instead of silently dropping it.
            ratios_prefix = ratios[: max(1, oracle.remaining // len(directions))]
            batch = _profile_points(
                current_x, directions, ratios_prefix, radius, problem.bound
            )
            batch = batch[: oracle.remaining]
            if len(batch) == 0:
                break
        else:
            batch = _profile_points(current_x, directions, ratios, radius, problem.bound)

        predictor = None
        points_before, values_before = cache.arrays()
        if len(cache) >= 3 and kind == "near":
            predictor = LocalRBF(
                points_before,
                values_before,
                current_x,
                radius,
                max_points=config.rbf_points,
                ridge=config.rbf_ridge,
                bandwidth_scale=config.rbf_bandwidth_scale,
                mean_points=config.rbf_mean_points,
            )

        actual = np.array([oracle.evaluate(point) for point in batch], dtype=float)
        cache.add(batch, actual)
        if kind == "full":
            stats["full_rounds"] += 1
            stats["refresh_query_cost"] += len(batch)
            last_refresh_round = stats["rounds"]
        else:
            stats["near_rounds"] += 1
            stats["near_query_cost"] += len(batch)

        if predictor is not None and len(actual) >= 2:
            predicted = predictor.predict(batch)
            rmse = float(np.sqrt(np.mean((predicted - actual) ** 2)))
            spread = float(np.std(actual))
            scale_y = max(abs(current_f), float(np.mean(np.abs(actual))), 1.0)
            if anomaly_ema is None:
                anomaly_ema = max(rmse, 0.1 * spread, 1e-8)
            z = rmse / max(anomaly_ema, 0.05 * spread, 1e-6 * scale_y, 1e-10)
            stats["trigger_z"].append(z)
            anomaly_ema = 0.7 * anomaly_ema + 0.3 * max(rmse, 1e-12)
            if z > config.residual_threshold:
                consecutive_anomalies += 1
            else:
                consecutive_anomalies = 0
        elif kind == "near":
            z = 0.0
            consecutive_anomalies = 0
        else:
            z = 0.0

        # Candidate pool: newly evaluated points plus cached points no farther
        # than the largest full-profile radius from the current center.
        cached_points, cached_values = cache.arrays()
        distances = np.linalg.norm(cached_points - current_x, axis=1)
        eligible = distances <= max(config.radii_full) * radius + 1e-12
        if not np.any(eligible):
            eligible[np.argmin(distances)] = True
        pool_idx = np.flatnonzero(eligible)
        best_local_idx = int(pool_idx[np.argmin(cached_values[pool_idx])])
        candidate_x = cached_points[best_local_idx]
        candidate_f = float(cached_values[best_local_idx])
        improvement = current_f - candidate_f
        accepted = improvement > max(1e-12, 1e-9 * max(abs(current_f), 1.0))
        if accepted:
            old_best = current_f
            current_x = candidate_x.copy()
            current_f = candidate_f
            stats["accepted_moves"] += 1
            if not np.any(np.all(np.isclose(batch, candidate_x, rtol=0.0, atol=1e-13), axis=1)):
                stats["cache_moves"] += 1
            radius = min(config.radius_max, radius * config.radius_expand)
        else:
            stats["rejected_moves"] += 1
            radius = max(config.radius_min, radius * config.radius_shrink)

        if policy == "surprise":
            cooled_down = (
                stats["rounds"] - last_refresh_round
                >= config.minimum_refresh_interval
            )
            triggered = consecutive_anomalies >= config.consecutive_triggers
            if triggered and cooled_down:
                need_full = True
                stats["surprise_triggers"] += 1
                consecutive_anomalies = 0
            else:
                need_full = False
        else:
            need_full = False

    return {
        "algorithm": f"etmrds_{policy}",
        "seed": seed,
        "config": asdict(config),
        "stats": stats,
        "queries": oracle.queries,
        "best_value": oracle.best_value,
        "best_x": (oracle.best_x if oracle.best_x is not None else x0).tolist(),
    }


def run_etmrds(
    oracle: BudgetedOracle, seed: int, config: ETConfig, policy: str
) -> dict[str, Any]:
    if policy not in {"surprise", "periodic", "never", "local"}:
        raise ValueError(policy)
    return _run_etmrds_policy(oracle, seed, config, policy)


def run_cobyqa(oracle: BudgetedOracle, seed: int, config: dict[str, Any] | None = None) -> dict[str, Any]:
    del seed
    config = config or {}
    problem = oracle.problem
    calls = {"n": 0}

    def objective(x: np.ndarray) -> float:
        calls["n"] += 1
        return oracle.evaluate(x)

    options = {
        "maxfev": oracle.budget,
        "initial_tr_radius": float(config.get("initial_tr_radius", 0.75)),
        "final_tr_radius": 1e-10,
        "disp": False,
    }
    bounds = [(-problem.bound, problem.bound)] * problem.dim
    result = minimize(objective, problem.x0.copy(), method="COBYQA", bounds=bounds, options=options)
    return {
        "algorithm": "cobyqa",
        "seed": 0,
        "queries": oracle.queries,
        "best_value": oracle.best_value,
        "best_x": (oracle.best_x if oracle.best_x is not None else problem.x0).tolist(),
        "stats": {
            "success": bool(result.success),
            "message": str(result.message),
            "solver_nfev": int(result.nfev),
            "wrapper_calls": calls["n"],
        },
    }


def run_cmaes(oracle: BudgetedOracle, seed: int, config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or {}
    problem = oracle.problem
    lower = -problem.bound
    upper = problem.bound
    opts = {
        "bounds": [[lower] * problem.dim, [upper] * problem.dim],
        "maxfevals": oracle.budget,
        "popsize": max(8, 4 + int(3.0 * math.log(max(problem.dim, 2)))),
        "CMA_mirrors": False,
        "seed": int(seed),
        "verbose": -9,
        "verb_disp": 0,
        "verb_log": 0,
        "tolfun": float(config.get("tolfun", 1e-12)),
        "tolx": float(config.get("tolx", 1e-11)),
    }
    es = cma.CMAEvolutionStrategy(
        problem.x0.copy(),
        float(config.get("sigma0", 0.6)),
        opts,
    )
    generations = 0
    while not es.stop() and oracle.remaining > 0:
        points = np.asarray(es.ask(), dtype=float)
        points = points[: oracle.remaining]
        values = [oracle.evaluate(point) for point in points]
        es.tell(points[: len(values)], values)
        generations += 1
    return {
        "algorithm": "cmaes",
        "seed": int(seed),
        "queries": oracle.queries,
        "best_value": oracle.best_value,
        "best_x": (oracle.best_x if oracle.best_x is not None else problem.x0).tolist(),
        "stats": {
            "generations": generations,
            "stop": dict(es.stop()),
        },
    }


def run_algorithm(
    name: str,
    oracle: BudgetedOracle,
    seed: int,
    *,
    et_config: ETConfig | dict[str, Any] | None = None,
    baseline_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if name.startswith("etmrds_"):
        policy = name.removeprefix("etmrds_")
        if isinstance(et_config, dict):
            cfg = ETConfig(**et_config)
        else:
            cfg = et_config or ETConfig()
        return run_etmrds(oracle, seed, cfg, policy)
    if name == "cobyqa":
        return run_cobyqa(oracle, seed, baseline_config)
    if name == "cmaes":
        return run_cmaes(oracle, seed, baseline_config)
    raise ValueError(f"unknown algorithm: {name}")
