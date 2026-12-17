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
import pandas as pd

from .environment import NavConfig
from .maps import MAP_FAMILIES, generate_map
from .policies import POLICIES, run_policy


def _run_one(
    family: str,
    map_idx: int,
    seed: int,
    policy: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    cfg = NavConfig(**config)
    terrain = generate_map(family, map_idx)
    started = time.perf_counter()
    error = None
    try:
        result = run_policy(terrain, policy, seed, cfg)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        result = {
            "family": family,
            "map_idx": map_idx,
            "map_seed": terrain.seed,
            "policy": policy,
            "seed": seed,
            "achieved_goal": False,
            "timeout": True,
            "j_total": float("nan"),
            "oracle_cost": float(terrain.oracle()[2]),
            "path_gap_normalized": float("nan"),
            "total_gap_normalized": float("nan"),
        }
    result["error"] = error
    result["wall_seconds"] = time.perf_counter() - started
    result["run_id"] = f"{family}_m{map_idx}_s{seed}_{policy}"
    return result


def run_pilot(
    *,
    families: list[str],
    maps_per_family: int,
    map_start: int,
    seeds: int,
    policies: list[str],
    config: dict[str, Any],
    n_jobs: int,
    output: Path,
    phase: str,
) -> pd.DataFrame:
    tasks = [
        (family, map_idx, seed, policy)
        for family in families
        for map_idx in range(map_start, map_start + maps_per_family)
        for seed in range(seeds)
        for policy in policies
    ]
    started = time.perf_counter()
    print(f"[{phase}] tasks={len(tasks)} n_jobs={n_jobs}", flush=True)
    rows = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(
        delayed(_run_one)(family, map_idx, seed, policy, config)
        for family, map_idx, seed, policy in tasks
    )
    frame = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    metadata = {
        "phase": phase,
        "tasks": len(tasks),
        "wall_seconds": time.perf_counter() - started,
        "families": families,
        "maps_per_family": maps_per_family,
        "map_start": map_start,
        "seeds": seeds,
        "policies": policies,
        "nav_config": config,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "n_jobs": n_jobs,
        "output": str(output),
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[{phase}] wrote {len(frame)} rows to {output}", flush=True)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="pilot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--maps", type=int, default=12)
    parser.add_argument("--map-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--families", default="S_single,Y_hidden_fork,D_deceptive,R_random")
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument("--n-jobs", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    args = parser.parse_args()
    payload = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    nav = asdict(NavConfig(**payload.get("nav_config", {})))
    run_pilot(
        families=[x.strip() for x in args.families.split(",") if x.strip()],
        maps_per_family=args.maps,
        map_start=args.map_start,
        seeds=args.seeds,
        policies=[x.strip() for x in args.policies.split(",") if x.strip()],
        config=nav,
        n_jobs=args.n_jobs,
        output=args.output,
        phase=args.phase,
    )


if __name__ == "__main__":
    main()
