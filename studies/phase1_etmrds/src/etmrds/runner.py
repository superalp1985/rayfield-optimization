from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from .algorithms import ETConfig, run_algorithm
from .functions import FAMILIES, make_problem
from .oracle import BudgetedOracle

DEFAULT_ALGORITHMS = (
    "etmrds_surprise",
    "etmrds_periodic",
    "etmrds_never",
    "etmrds_local",
    "cobyqa",
    "cmaes",
)


def _algorithm_seed(family: str, dim: int, instance_idx: int, rep: int) -> int:
    ss = np.random.SeedSequence(
        [8675309, FAMILIES.index(family), int(dim), int(instance_idx), int(rep)]
    )
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _queries_to_target(history_values: list[float], target: float) -> int | None:
    for i, value in enumerate(history_values, start=1):
        if value <= target:
            return i
    return None


def run_one(
    family: str,
    dim: int,
    instance_idx: int,
    rep: int,
    algorithm: str,
    budget: int,
    et_config: dict[str, Any] | None,
    baseline_config: dict[str, Any] | None,
    target_tolerance: float = 0.01,
    raise_on_exhaustion: bool = False,
) -> dict[str, Any]:
    problem = make_problem(family, dim, instance_idx)
    alg_seed = _algorithm_seed(family, dim, instance_idx, rep)
    oracle = BudgetedOracle(problem, budget, raise_on_exhaustion=raise_on_exhaustion)
    started = time.perf_counter()
    error = None
    result: dict[str, Any]
    try:
        result = run_algorithm(
            algorithm,
            oracle,
            alg_seed,
            et_config=et_config,
            baseline_config=baseline_config,
        )
    except Exception as exc:  # preserve failed runs in the result table
        error = f"{type(exc).__name__}: {exc}"
        result = {
            "algorithm": algorithm,
            "seed": alg_seed,
            "queries": oracle.queries,
            "best_value": oracle.best_value,
            "best_x": (oracle.best_x if oracle.best_x is not None else problem.x0).tolist(),
            "stats": {},
        }
    elapsed = time.perf_counter() - started
    values = [entry.value for entry in oracle.history]
    target = problem.target_value(target_tolerance)
    milestones = sorted({m for m in (50, 100, 150, 250, 500, 1000, 2000) if m <= budget})
    curve: dict[str, float | None] = {}
    running_best = float("inf")
    milestone_set = set(milestones)
    for q, value in enumerate(values, start=1):
        running_best = min(running_best, value)
        if q in milestone_set:
            curve[str(q)] = float(problem.normalized_gap(running_best))

    best_value = float(oracle.best_value)
    gap = problem.gap(best_value)
    normalized_gap = problem.normalized_gap(best_value)
    q_to_target = _queries_to_target(values, target)
    return {
        "run_id": f"{family}_d{dim}_i{instance_idx}_rep{rep}_{algorithm}",
        "family": family,
        "dim": dim,
        "instance_idx": instance_idx,
        "instance_seed": problem.instance_seed,
        "rep": rep,
        "algorithm_seed": alg_seed,
        "algorithm": algorithm,
        "budget": budget,
        "queries": oracle.queries,
        "overflow_requests": oracle.overflow_requests,
        "best_value": best_value,
        "gap": gap,
        "normalized_gap": normalized_gap,
        "target_value": target,
        "target_reached": q_to_target is not None,
        "queries_to_target": q_to_target,
        "elapsed_seconds": elapsed,
        "error": error,
        "curve_json": json.dumps(curve, sort_keys=True),
        "stats_json": json.dumps(result.get("stats", {}), sort_keys=True),
        "best_x_json": json.dumps(result.get("best_x", []), sort_keys=True),
    }


def run_grid(
    *,
    algorithms: list[str],
    families: list[str],
    dims: list[int],
    instances_per_cell: int,
    instance_start: int,
    reps: int,
    budget: int,
    et_config: dict[str, Any] | None,
    baseline_config: dict[str, Any] | None,
    n_jobs: int,
    target_tolerance: float,
    output_path: Path,
    phase: str,
) -> pd.DataFrame:
    tasks = [
        (family, dim, instance_idx, rep, algorithm)
        for family in families
        for dim in dims
        for instance_idx in range(instance_start, instance_start + instances_per_cell)
        for rep in range(reps)
        for algorithm in algorithms
    ]
    started = time.perf_counter()
    print(
        f"[{phase}] tasks={len(tasks)} algorithms={algorithms} "
        f"budget={budget} n_jobs={n_jobs}",
        flush=True,
    )
    rows = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(
        delayed(run_one)(
            family,
            dim,
            idx,
            rep,
            algorithm,
            budget,
            et_config,
            baseline_config,
            target_tolerance,
            False,
        )
        for family, dim, idx, rep, algorithm in tasks
    )
    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    metadata = {
        "phase": phase,
        "created_unix": time.time(),
        "wall_seconds": time.perf_counter() - started,
        "algorithms": algorithms,
        "families": families,
        "dims": dims,
        "instances_per_cell": instances_per_cell,
        "instance_start": instance_start,
        "reps": reps,
        "budget": budget,
        "et_config": et_config,
        "baseline_config": baseline_config,
        "target_tolerance": target_tolerance,
        "n_jobs": n_jobs,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "output": str(output_path),
    }
    output_path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[{phase}] wrote {len(frame)} rows to {output_path}", flush=True)
    return frame


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--n-jobs", type=int, default=max(1, min(12, os.cpu_count() or 1)))
    args = parser.parse_args()

    payload = json.loads(args.config.read_text(encoding="utf-8"))
    et_config = payload.get("et_config", {})
    if isinstance(et_config, dict):
        allowed = set(ETConfig.__dataclass_fields__)
        unknown = set(et_config) - allowed
        if unknown:
            raise ValueError(f"unknown et_config keys: {sorted(unknown)}")
        et_config = asdict(ETConfig(**et_config))
    run_grid(
        algorithms=payload.get("algorithms", list(DEFAULT_ALGORITHMS)),
        families=payload.get("families", list(FAMILIES)),
        dims=[int(x) for x in payload.get("dims", [2, 5, 10])],
        instances_per_cell=int(payload["instances_per_cell"]),
        instance_start=int(payload.get("instance_start", 0)),
        reps=int(payload["reps"]),
        budget=int(payload["budget"]),
        et_config=et_config,
        baseline_config=payload.get("baseline_config", {}),
        n_jobs=args.n_jobs,
        target_tolerance=float(payload.get("target_tolerance", 0.01)),
        output_path=args.output,
        phase=args.phase,
    )


if __name__ == "__main__":
    main()
