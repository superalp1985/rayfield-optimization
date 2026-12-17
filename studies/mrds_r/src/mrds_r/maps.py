from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

N_X = 65
N_Y = 129
START_Y = 64
GOAL_X = N_X - 1
MAP_FAMILIES = ("S_single", "Y_hidden_fork", "D_deceptive", "M_multi", "R_random")


@dataclass(frozen=True)
class TerrainMap:
    family: str
    map_idx: int
    seed: int
    cost: np.ndarray
    meta: dict[str, Any]

    @property
    def name(self) -> str:
        return f"{self.family}_m{self.map_idx}"

    def oracle(self) -> tuple[np.ndarray, np.ndarray, float]:
        return oracle_dp(self.cost)


def _random_walk_center(
    rng: np.random.Generator,
    start_y: float,
    *,
    x_start: int = 0,
    x_end: int = N_X - 1,
    persistence: float = 0.82,
    margin: float = 8.0,
) -> np.ndarray:
    center = np.full(N_X, np.nan, dtype=float)
    y = float(start_y)
    velocity = 0.0
    for x in range(x_start, x_end + 1):
        if x == x_start:
            velocity = float(rng.choice([-1.0, 0.0, 1.0]) * 0.35)
        else:
            innovation = float(rng.normal(0.0, 0.32))
            velocity = persistence * velocity + (1.0 - persistence) * innovation
            velocity = float(np.clip(velocity, -0.85, 0.85))
            y += velocity
            if y < margin:
                y = margin
                velocity = abs(velocity) + 0.1
            if y > N_Y - 1 - margin:
                y = N_Y - 1 - margin
                velocity = -abs(velocity) - 0.1
        center[x] = y
    return center


def _corridor_layer(
    center: np.ndarray,
    *,
    base: float,
    width: float,
    peak: float = 1.5,
    x_start: int = 0,
    x_end: int = N_X - 1,
) -> np.ndarray:
    layer = np.full((N_X, N_Y), np.inf, dtype=float)
    ys = np.arange(N_Y, dtype=float)
    for x in range(x_start, x_end + 1):
        if np.isnan(center[x]):
            continue
        distance = np.abs(ys - center[x])
        layer[x] = base + (peak - base) * np.minimum(1.0, (distance / width) ** 2)
    return layer


def _spatial_noise(rng: np.random.Generator, sigma: tuple[float, float] = (2.0, 1.4)) -> np.ndarray:
    raw = rng.standard_normal((N_X, N_Y))
    smooth = gaussian_filter(raw, sigma=sigma, mode="reflect")
    smooth -= smooth.mean()
    scale = max(float(smooth.std()), 1e-12)
    return smooth / scale


def _attach_ramp(
    center: np.ndarray,
    fork_x: int,
    target_y: float,
    ramp_len: int,
    end_x: int = N_X - 1,
) -> np.ndarray:
    out = np.full(N_X, np.nan, dtype=float)
    start_y = float(center[fork_x])
    for x in range(fork_x, end_x + 1):
        if x <= fork_x + ramp_len:
            frac = (x - fork_x) / max(ramp_len, 1)
            out[x] = (1.0 - frac) * start_y + frac * target_y
        else:
            out[x] = target_y
    return out


def _rejoin_branch(
    base_center: np.ndarray,
    fork_x: int,
    side: int,
    *,
    divergence: float,
    ramp_len: int,
    hold_len: int,
    merge_len: int,
) -> tuple[np.ndarray, int]:
    branch = np.full(N_X, np.nan, dtype=float)
    for x in range(fork_x, N_X):
        base_y = float(base_center[x])
        target = float(
            np.clip(
                base_y + side * divergence,
                6.0,
                N_Y - 7.0,
            )
        )
        if x <= fork_x + ramp_len:
            frac = (x - fork_x) / max(ramp_len, 1)
            y = (1.0 - frac) * float(base_center[fork_x]) + frac * target
        elif x <= fork_x + ramp_len + hold_len:
            y = target
        elif x <= fork_x + ramp_len + hold_len + merge_len:
            frac = (x - (fork_x + ramp_len + hold_len)) / max(merge_len, 1)
            y = (1.0 - frac) * target + frac * base_y
        else:
            y = base_y
        # Ensure adjacent layers remain reachable by a forward move.
        if x > fork_x:
            y = float(np.clip(y, branch[x - 1] - 0.95, branch[x - 1] + 0.95))
        branch[x] = y
    merge_start = min(N_X - 1, fork_x + ramp_len + hold_len)
    return branch, merge_start


def _base_corridor(
    rng: np.random.Generator,
    *,
    base: float | None = None,
    width: float | None = None,
) -> tuple[np.ndarray, float, float]:
    center = _random_walk_center(rng, START_Y + rng.uniform(-2.0, 2.0))
    a = float(base if base is not None else rng.uniform(0.85, 1.08))
    w = float(width if width is not None else rng.uniform(3.2, 5.0))
    return center, a, w


def generate_map(family: str, map_idx: int) -> TerrainMap:
    if family not in MAP_FAMILIES:
        raise ValueError(f"unknown map family: {family}")
    ss = np.random.SeedSequence([20261218, MAP_FAMILIES.index(family), int(map_idx)])
    seed = int(ss.generate_state(1, dtype=np.uint32)[0])
    rng = np.random.default_rng(ss)
    meta: dict[str, Any] = {}

    if family == "R_random":
        raw = rng.standard_normal((N_X, N_Y))
        smooth = gaussian_filter(raw, sigma=(7.0, 4.5), mode="reflect")
        lo, hi = np.quantile(smooth, [0.01, 0.99])
        cost = 0.25 + 1.75 * np.clip((smooth - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        cost[:, :2] = 2.0
        cost[:, -2:] = 2.0
        cost[0, :] = np.where(np.arange(N_Y) == START_Y, 0.5, 2.0)
        return TerrainMap(family, map_idx, seed, cost, meta)

    base_center, base_cost, base_width = _base_corridor(rng)
    cost = _corridor_layer(base_center, base=base_cost, width=base_width)
    meta["base_cost"] = base_cost
    meta["base_width"] = base_width

    if family == "Y_hidden_fork":
        fork_x = int(rng.integers(8, 36))
        side = int(rng.choice([-1, 1]))
        divergence = float(rng.uniform(17.0, 30.0))
        ramp_len = int(rng.integers(4, 8))
        hold_len = int(rng.integers(20, 36))
        merge_len = int(rng.integers(6, 11))
        hidden_center, merge_start = _rejoin_branch(
            base_center,
            fork_x,
            side,
            divergence=divergence,
            ramp_len=ramp_len,
            hold_len=hold_len,
            merge_len=merge_len,
        )
        hidden_base = float(rng.uniform(0.29, 0.46))
        hidden_width = float(rng.uniform(1.6, 2.8))
        entry_len = int(rng.integers(3, 6))
        entry_cost = float(rng.uniform(1.25, 1.52))
        hidden = _corridor_layer(
            hidden_center,
            base=hidden_base,
            width=hidden_width,
            x_start=fork_x,
        )
        # The fork initially looks locally worse than staying in the broad
        # base corridor. Only longer-range sensing sees the sustained cheap
        # section after this short entry barrier.
        ys = np.arange(N_Y, dtype=float)
        for x in range(fork_x, min(N_X, fork_x + entry_len)):
            distance = np.abs(ys - hidden_center[x])
            hidden[x] = entry_cost + (1.7 - entry_cost) * np.minimum(
                1.0, (distance / hidden_width) ** 2
            )
        # After the improvement window, raise the branch price back toward
        # the baseline corridor while it re-merges.
        end_cheap = min(N_X - 1, fork_x + ramp_len + hold_len)
        for x in range(end_cheap + 1, N_X):
            frac = min(1.0, (x - end_cheap) / max(merge_len, 1))
            hidden[x] += frac * max(0.0, base_cost - hidden_base)
        cost = np.minimum(cost, hidden)
        meta.update(
            {
                "fork_x": fork_x,
                "side": side,
                "divergence": divergence,
                "ramp_len": ramp_len,
                "hold_len": hold_len,
                "merge_len": merge_len,
                "merge_start": merge_start,
                "hidden_cost": hidden_base,
                "hidden_width": hidden_width,
                "entry_len": entry_len,
                "entry_cost": entry_cost,
            }
        )

    elif family == "D_deceptive":
        fork_x = int(rng.integers(10, 34))
        side = int(rng.choice([-1, 1]))
        divergence = float(rng.uniform(9.0, 15.0))
        ramp_len = int(math.ceil(divergence)) + int(rng.integers(1, 3))
        decoy, _ = _rejoin_branch(
            base_center,
            fork_x,
            side,
            divergence=divergence,
            ramp_len=ramp_len,
            hold_len=14,
            merge_len=10,
        )
        decoy_layer = _corridor_layer(
            decoy,
            base=0.30,
            width=float(rng.uniform(1.8, 2.8)),
            x_start=fork_x,
        )
        bait_end = min(N_X - 2, fork_x + 5)
        for x in range(bait_end + 1, N_X):
            frac = min(1.0, (x - bait_end) / 3.0)
            decoy_layer[x] += frac * (1.75 - 0.30)
        cost = np.minimum(cost, decoy_layer)
        meta.update(
            {
                "fork_x": fork_x,
                "side": side,
                "divergence": divergence,
                "bait_end": bait_end,
            }
        )

    elif family == "M_multi":
        fork_positions = sorted(rng.choice(np.arange(7, 42), size=4, replace=False).tolist())
        corridors = []
        for idx, fork_x in enumerate(fork_positions):
            side = -1 if idx % 2 == 0 else 1
            divergence = float(rng.uniform(9.0, 28.0))
            ramp_len = int(rng.integers(4, 9))
            target = float(np.clip(base_center[fork_x] + side * divergence, 7.0, N_Y - 8.0))
            center = _attach_ramp(base_center, fork_x, target, ramp_len)
            quality = float(rng.uniform(0.30, 0.75))
            layer = _corridor_layer(
                center,
                base=quality,
                width=float(rng.uniform(1.8, 3.4)),
                x_start=fork_x,
            )
            cost = np.minimum(cost, layer)
            corridors.append({"fork_x": fork_x, "side": side, "quality": quality})
        meta["corridors"] = corridors

    # Slightly correlated roughness prevents perfect piecewise-quadratic fits.
    cost += 0.045 * _spatial_noise(rng)
    cost = np.clip(cost, 0.25, 2.0)
    # Keep exact starting row observable and reachable.
    cost[0, :] = 2.0
    cost[0, START_Y] = 0.5
    return TerrainMap(family, map_idx, seed, cost, meta)


def oracle_dp(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    nx, ny = cost.shape
    value = np.zeros((nx, ny), dtype=float)
    action = np.zeros((nx - 1, ny), dtype=np.int8)
    for x in range(nx - 2, -1, -1):
        best = np.full(ny, np.inf)
        best_delta = np.zeros(ny, dtype=np.int8)
        for delta in (-1, 0, 1):
            y2 = np.arange(ny) + delta
            valid = (y2 >= 0) & (y2 < ny)
            cand = np.full(ny, np.inf)
            cand[valid] = cost[x + 1, y2[valid]] + value[x + 1, y2[valid]]
            better = cand < best
            best[better] = cand[better]
            best_delta[better] = delta
        value[x] = best
        action[x] = best_delta
    return value, action, float(value[0, START_Y])


def optimal_path(action: np.ndarray, y0: int = START_Y) -> list[tuple[int, int]]:
    path = [(0, int(y0))]
    y = int(y0)
    for x in range(action.shape[0]):
        y += int(action[x, y])
        path.append((x + 1, y))
    return path


def cost_to_go(
    value: np.ndarray,
    *,
    x: int,
    y: int,
    delta_sequence: list[int] | tuple[int, ...],
    costs: np.ndarray,
) -> float | None:
    """Path cost of forced deltas followed by the oracle continuation."""
    total = 0.0
    xx, yy = int(x), int(y)
    ny = costs.shape[1]
    for delta in delta_sequence:
        xx += 1
        yy += int(delta)
        if xx >= costs.shape[0] or yy < 0 or yy >= ny:
            return None
        total += float(costs[xx, yy])
    return total + float(value[xx, yy])
