from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Any

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from .environment import NavConfig, NavigationEnv
from .maps import GOAL_X, N_Y, generate_map
from .policies import (
    PolicyState,
    _local_extra_queries,
    _policy_scan_design,
    _recent_mean,
    _trial_deltas,
    initialize_policy,
    probe_farfield,
)

SNAPSHOT_POLICIES = (
    "fixed_repeat",
    "fixed_dense",
    "iid_angles",
    "rotating_frame",
    "coverage_first",
    "local_extra",
)


def _local_rollout_cost(cost: np.ndarray, x: int, y: int, prev_delta: int) -> float:
    total = 0.0
    xx, yy = int(x), int(y)
    prev = int(prev_delta)
    while xx < GOAL_X:
        choices: list[tuple[float, int]] = []
        for delta in (-1, 0, 1):
            ny = yy + delta
            if 0 <= ny < N_Y:
                score = float(cost[xx + 1, ny]) + 0.025 * abs(delta - prev)
                choices.append((score, delta))
        _, chosen = min(choices, key=lambda item: (item[0], abs(item[1]), item[1]))
        xx += 1
        yy += chosen
        total += float(cost[xx, yy])
        prev = chosen
    return float(total)


def _candidate_true_total(
    cost: np.ndarray, x: int, y: int, prev_delta: int, angle_deg: float, steps: int
) -> tuple[float | None, list[int]]:
    deltas = _trial_deltas(angle_deg, steps)
    xx, yy = int(x), int(y)
    total = 0.0
    for delta in deltas:
        xx += 1
        yy += delta
        if xx > GOAL_X or not (0 <= yy < N_Y):
            return None, deltas
        total += float(cost[xx, yy])
    total += _local_rollout_cost(cost, xx, yy, deltas[-1])
    return float(total), deltas


def _capture_local_snapshots(
    family: str,
    map_idx: int,
    seed: int,
    config: NavConfig,
    positions: tuple[int, ...],
) -> list[dict[str, Any]]:
    terrain = generate_map(family, map_idx)
    env = NavigationEnv(terrain, config)
    state = initialize_policy(env, "local_only", seed, config)
    wanted = set(int(x) for x in positions)
    snapshots: list[dict[str, Any]] = []
    while not env.achieved_goal and env.time_remaining > 0:
        if env.x in wanted and env.x not in {s["x"] for s in snapshots}:
            snapshots.append(
                {
                    "x": env.x,
                    "y": env.y,
                    "prev_delta": state.previous_delta,
                    "initial_angles": state.initial_angles,
                    "env": env.clone(),
                    "recent": list(state.recent_costs),
                }
            )
        scored: list[tuple[float, int, float]] = []
        for delta in (-1, 0, 1):
            yy = env.y + delta
            if not (0 <= yy < N_Y):
                continue
            observed = env.observe_if_budget(env.x + 1, yy)
            if observed is None:
                continue
            penalty = 0.5 * config.turning_penalty * abs(delta - state.previous_delta)
            scored.append((observed + penalty, delta, observed))
        if not scored:
            break
        _, chosen_delta, _ = min(scored, key=lambda item: (item[0], abs(item[1]), item[1]))
        entered = env.forward(chosen_delta)
        state.previous_delta = chosen_delta
        state.recent_costs.append(entered)
    return snapshots


def _evaluate_snapshot(
    env: NavigationEnv,
    policy: str,
    rng: np.random.Generator,
    initial_angles: tuple[float, ...],
    angle_history: list[float],
    prev_delta: int,
    recent: list[float],
    config: NavConfig,
) -> tuple[dict[str, Any], list[float]]:
    x, y = env.x, env.y
    continue_cost = _local_rollout_cost(env.cost, x, y, prev_delta)
    row: dict[str, Any] = {
        "x": x,
        "y": y,
        "continue_cost": continue_cost,
        "policy": policy,
    }
    if policy == "local_extra":
        targets = _local_extra_queries(env)
        row.update(
            {
                "angles": [],
                "n_candidates": 0,
                "predicted_gain": np.nan,
                "reported_angle": np.nan,
                "reported_true_gain": np.nan,
                "reported_good_05": False,
                "any_good_05": False,
                "oracle_best_candidate_gain": np.nan,
                "queries_after": env.queries_used,
                "new_queries": env.queries_used - len(env.observations) + len(targets),
            }
        )
        return row, angle_history

    state = PolicyState(
        rng=rng,
        initial_angles=initial_angles,
        committed_angle=0.0,
        committed_delta=0,
        commitment_remaining=0,
        recent_costs=deque(recent, maxlen=6),
        previous_delta=prev_delta,
        refresh_count=0,
        angle_history=list(angle_history),
    )
    angles, radii = _policy_scan_design(policy, state, config)
    before = env.queries_used
    recent_mean = _recent_mean(env, state.recent_costs)
    candidates = probe_farfield(env, angles, radii)
    best = min(candidates, key=lambda c: c.score)
    predicted_gain = recent_mean - best.score
    true_rows = []
    for cand in candidates:
        total, deltas = _candidate_true_total(
            env.cost, x, y, prev_delta, cand.angle_deg, config.trial_steps
        )
        if total is None:
            continue
        gain = continue_cost - total
        true_rows.append((gain, cand.angle_deg, total, deltas))
    if true_rows:
        best_true_gain, best_true_angle, _, _ = max(true_rows, key=lambda item: item[0])
    else:
        best_true_gain, best_true_angle = float("nan"), float("nan")
    reported_true = next(
        (gain for gain, angle, _, _ in true_rows if angle == best.angle_deg), float("nan")
    )
    row.update(
        {
            "angles": list(angles),
            "n_candidates": len(candidates),
            "predicted_gain": float(predicted_gain),
            "reported_angle": float(best.angle_deg),
            "reported_true_gain": float(reported_true),
            "reported_good_05": bool(
                predicted_gain > config.epsilon
                and np.isfinite(reported_true)
                and reported_true >= 0.5
            ),
            "any_good_05": bool(np.isfinite(best_true_gain) and best_true_gain >= 0.5),
            "oracle_best_candidate_gain": float(best_true_gain),
            "oracle_best_candidate_angle": float(best_true_angle),
            "new_queries": env.queries_used - before,
            "queries_after": env.queries_used,
        }
    )
    updated_history = list(angle_history) + list(angles)
    return row, updated_history


def _run_snapshot_trajectory(
    family: str,
    map_idx: int,
    seed: int,
    positions: tuple[int, ...],
    config: NavConfig,
) -> list[dict[str, Any]]:
    snapshots = _capture_local_snapshots(family, map_idx, seed, config, positions)
    rows: list[dict[str, Any]] = []
    for p_idx, policy in enumerate(SNAPSHOT_POLICIES):
        rng = np.random.default_rng(
            np.random.SeedSequence([998877, map_idx, seed, p_idx])
        )
        initial_angles = snapshots[0]["initial_angles"]
        history = list(initial_angles)
        for s_idx, snap in enumerate(snapshots):
            env = snap["env"].clone()
            if policy == "local_extra":
                before = env.queries_used
                _local_extra_queries(env)
                row = {
                    "x": env.x,
                    "y": env.y,
                    "continue_cost": _local_rollout_cost(
                        env.cost, env.x, env.y, snap["prev_delta"]
                    ),
                    "policy": policy,
                    "angles": [],
                    "n_candidates": 0,
                    "predicted_gain": np.nan,
                    "reported_angle": np.nan,
                    "reported_true_gain": np.nan,
                    "reported_good_05": False,
                    "any_good_05": False,
                    "oracle_best_candidate_gain": np.nan,
                    "new_queries": env.queries_used - before,
                    "queries_after": env.queries_used,
                }
            else:
                row, history = _evaluate_snapshot(
                    env,
                    policy,
                    rng,
                    initial_angles,
                    history,
                    snap["prev_delta"],
                    snap["recent"],
                    config,
                )
            row.update(
                {
                    "family": family,
                    "map_idx": map_idx,
                    "seed": seed,
                    "snapshot_idx": s_idx,
                }
            )
            rows.append(row)
    return rows


def run_snapshot_experiment(
    *,
    families: list[str],
    maps_per_family: int,
    map_start: int,
    seeds: int,
    positions: tuple[int, ...],
    config: NavConfig,
    n_jobs: int,
    output: Path,
) -> pd.DataFrame:
    tasks = [
        (family, map_idx, seed)
        for family in families
        for map_idx in range(map_start, map_start + maps_per_family)
        for seed in range(seeds)
    ]
    started = time.perf_counter()
    nested = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(
        delayed(_run_snapshot_trajectory)(family, map_idx, seed, positions, config)
        for family, map_idx, seed in tasks
    )
    rows = [row for trajectory in nested for row in trajectory]
    frame = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    metadata = {
        "tasks": len(tasks),
        "snapshot_rows": len(frame),
        "wall_seconds": time.perf_counter() - started,
        "families": families,
        "maps_per_family": maps_per_family,
        "map_start": map_start,
        "seeds": seeds,
        "positions": positions,
        "policies": SNAPSHOT_POLICIES,
        "nav_config": asdict(config),
        "n_jobs": n_jobs,
        "output": str(output),
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[snapshot] wrote {len(frame)} rows to {output}", flush=True)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--maps", type=int, default=12)
    parser.add_argument("--map-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--families", default="S_single,Y_hidden_fork,D_deceptive,R_random")
    parser.add_argument("--positions", default="8,24,40,56")
    parser.add_argument("--n-jobs", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    args = parser.parse_args()
    payload = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    config = NavConfig(**payload.get("nav_config", {}))
    run_snapshot_experiment(
        families=[x.strip() for x in args.families.split(",") if x.strip()],
        maps_per_family=args.maps,
        map_start=args.map_start,
        seeds=args.seeds,
        positions=tuple(int(x) for x in args.positions.split(",")),
        config=config,
        n_jobs=args.n_jobs,
        output=args.output,
    )


if __name__ == "__main__":
    main()
