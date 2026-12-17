from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from .environment import NavConfig, NavigationEnv
from .maps import GOAL_X, N_Y, TerrainMap

BASE_ANGLES_DEG = (-45.0, -15.0, 15.0, 45.0)
POLICIES = (
    "local_only",
    "fixed_repeat",
    "fixed_dense",
    "iid_angles",
    "rotating_frame",
    "coverage_first",
    "local_extra",
)


@dataclass(frozen=True)
class ProbeCandidate:
    angle_deg: float
    score: float
    endpoints: tuple[tuple[int, int], ...]


@dataclass
class PolicyState:
    rng: np.random.Generator
    initial_angles: tuple[float, ...]
    committed_angle: float
    committed_delta: int
    commitment_remaining: int
    recent_costs: deque[float]
    previous_delta: int = 0
    refresh_count: int = 0
    schedule_index: int = 0
    failed_trials: int = 0
    trials: int = 0
    accepted_trials: int = 0
    predicted_eligible: int = 0
    angle_history: list[float] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)


def _reflect_angle(angle: float, cone: float) -> float:
    lo, hi = -cone, cone
    a = float(angle)
    # A triangle-wave reflection keeps rigid-frame spacing while respecting
    # the forward cone.
    span = hi - lo
    t = (a - lo) % (2.0 * span)
    return lo + (t if t <= span else 2.0 * span - t)


def _unique_sorted_angles(angles: list[float], decimals: int = 3) -> tuple[float, ...]:
    vals = sorted({round(float(a), decimals) for a in angles})
    return tuple(vals)


def _rotate_rigid_frame(base: tuple[float, ...], shift: float, cone: float) -> tuple[float, ...]:
    return _unique_sorted_angles([_reflect_angle(a + shift, cone) for a in base])


def iid_forward_angles(
    rng: np.random.Generator, count: int, cone: float
) -> tuple[float, ...]:
    for _ in range(100):
        angles = _unique_sorted_angles(rng.uniform(-cone, cone, size=count).tolist())
        if len(angles) == count:
            return angles
    # Extremely unlikely fallback: keep adding farthest random values.
    pool = sorted(rng.uniform(-cone, cone, size=count * 4).tolist())
    return tuple(pool[:count])


def coverage_angles(
    history: list[float], count: int, cone: float, step: float = 2.5
) -> tuple[float, ...]:
    grid = np.arange(-cone, cone + 1e-9, step)
    chosen: list[float] = []
    history_arr = np.asarray(history, dtype=float)
    for _ in range(count):
        if len(history_arr) == 0:
            distances = np.abs(grid)
        else:
            distances = np.min(np.abs(grid[:, None] - history_arr[None, :]), axis=1)
        for angle in chosen:
            distances[np.isclose(grid, angle)] = -1.0
        idx = int(np.argmax(distances))
        chosen.append(float(grid[idx]))
        history_arr = np.append(history_arr, float(grid[idx]))
    return _unique_sorted_angles(chosen)


def _trial_deltas(angle_deg: float, steps: int) -> list[int]:
    slope = math.tan(math.radians(angle_deg))
    total_dy = int(np.clip(round(steps * slope), -steps, steps))
    cumulative = [int(round(steps_axis * total_dy / steps)) for steps_axis in range(steps + 1)]
    return [cumulative[i + 1] - cumulative[i] for i in range(steps)]


def _endpoint_for_angle(
    x: int, y: int, radius: int, angle_deg: float
) -> tuple[int, int]:
    xx = min(GOAL_X, x + radius)
    dx = max(1, xx - x)
    dy = int(np.clip(round(dx * math.tan(math.radians(angle_deg))), -dx, dx))
    yy = int(np.clip(y + dy, 0, N_Y - 1))
    return xx, yy


def probe_farfield(
    env: NavigationEnv,
    angles: tuple[float, ...],
    radii: tuple[int, int],
) -> list[ProbeCandidate]:
    candidates: list[ProbeCandidate] = []
    for angle in angles:
        endpoints: list[tuple[int, int]] = []
        values: list[float] = []
        for radius in radii:
            xx, yy = _endpoint_for_angle(env.x, env.y, radius, angle)
            endpoints.append((xx, yy))
            values.append(env.observe(xx, yy, scan=True))
        candidates.append(
            ProbeCandidate(angle_deg=float(angle), score=float(np.mean(values)), endpoints=tuple(endpoints))
        )
    return candidates


def _recent_mean(env: NavigationEnv, recent: deque[float]) -> float:
    if recent:
        return float(np.mean(recent))
    return env.observe(env.x, env.y)


def _policy_scan_design(
    policy: str,
    state: PolicyState,
    config: NavConfig,
) -> tuple[tuple[float, ...], tuple[int, int]]:
    if policy == "fixed_repeat":
        return state.initial_angles, (6, 12)
    if policy == "fixed_dense":
        schedules = ((3, 9), (4, 10), (5, 11), (7, 13))
        radii = schedules[min(state.refresh_count, len(schedules) - 1)]
        return state.initial_angles, radii
    if policy == "iid_angles":
        return iid_forward_angles(state.rng, 4, config.cone_deg), (6, 12)
    if policy == "rotating_frame":
        shift = float(state.rng.uniform(-22.5, 22.5))
        return _rotate_rigid_frame(state.initial_angles, shift, config.cone_deg), (6, 12)
    if policy == "coverage_first":
        angles = coverage_angles(state.angle_history, 4, config.cone_deg)
        return angles, (6, 12)
    raise ValueError(policy)


def _local_extra_queries(env: NavigationEnv) -> list[tuple[int, int]]:
    targets: list[tuple[int, int]] = []
    offsets = {
        2: (-2, -1, 1, 2),
        3: (-2, -1, 1, 2),
    }
    for dx in (2, 3):
        for dy in offsets[dx]:
            xx = min(GOAL_X, env.x + dx)
            yy = int(np.clip(env.y + dy, 0, N_Y - 1))
            if (xx, yy) not in env.observations and env.queries_remaining > 0:
                env.observe(xx, yy, scan=True)
                targets.append((xx, yy))
    return targets


def initialize_policy(
    env: NavigationEnv,
    policy: str,
    seed: int,
    config: NavConfig,
) -> PolicyState:
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(-15.0, 15.0))
    initial = _rotate_rigid_frame(BASE_ANGLES_DEG, phase, config.cone_deg)
    state = PolicyState(
        rng=rng,
        initial_angles=initial,
        committed_angle=0.0,
        committed_delta=0,
        commitment_remaining=0,
        recent_costs=deque(maxlen=6),
        angle_history=list(initial),
    )
    if policy != "local_only":
        candidates = probe_farfield(env, initial, (6, 12))
        best = min(candidates, key=lambda c: c.score)
        state.committed_angle = best.angle_deg
        state.committed_delta = 1 if best.angle_deg > 7.5 else (-1 if best.angle_deg < -7.5 else 0)
        state.commitment_remaining = config.commit_steps
        state.events.append(
            {
                "event": "initial_scan",
                "x": env.x,
                "y": env.y,
                "time": env.time,
                "best_angle": best.angle_deg,
                "best_score": best.score,
                "queries": env.queries_used,
            }
        )
    return state


def _attempt_excursion(
    env: NavigationEnv,
    state: PolicyState,
    config: NavConfig,
    candidates: list[ProbeCandidate],
    recent_before: float,
    slack_before: int,
) -> None:
    best = min(candidates, key=lambda c: c.score)
    predicted_gain = recent_before - best.score
    event: dict[str, Any] = {
        "event": "probe",
        "x_before": env.x,
        "y_before": env.y,
        "time_before": env.time,
        "slack_before": slack_before,
        "angles": [c.angle_deg for c in candidates],
        "scores": [c.score for c in candidates],
        "best_angle": best.angle_deg,
        "best_score": best.score,
        "recent_mean": recent_before,
        "predicted_gain": predicted_gain,
        "trial": False,
        "accepted": False,
    }
    if predicted_gain <= config.epsilon:
        state.events.append(event)
        return
    state.predicted_eligible += 1
    if env.failed_trials >= config.risk_budget or slack_before < config.scan_time + 2 * config.trial_steps:
        event["blocked"] = "risk_or_slack"
        state.events.append(event)
        return
    trial_deltas = _trial_deltas(best.angle_deg, config.trial_steps)
    if env.x + len(trial_deltas) > GOAL_X:
        event["blocked"] = "near_goal"
        state.events.append(event)
        return
    recent_saved = deque(state.recent_costs, maxlen=state.recent_costs.maxlen)
    trial_costs: list[float] = []
    event["trial"] = True
    event["trial_deltas"] = trial_deltas
    try:
        for delta in trial_deltas:
            entered = env.forward(delta)
            trial_costs.append(entered)
            state.recent_costs.append(entered)
            if env.queries_remaining <= 0:
                raise RuntimeError("query budget exhausted during trial")
    except (RuntimeError, ValueError) as exc:
        # A partial trial is rolled back when possible and recorded as failed.
        performed = len(trial_costs)
        if performed:
            env.rollback(performed)
        env.failed_trials += 1
        state.failed_trials += 1
        state.recent_costs = recent_saved
        event["error"] = str(exc)
        event["accepted"] = False
        event["trial_mean"] = float(np.mean(trial_costs)) if trial_costs else None
        state.events.append(event)
        return
    trial_mean = float(np.mean(trial_costs))
    accepted = trial_mean <= recent_before - config.accept_margin
    event["trial_mean"] = trial_mean
    event["accepted"] = accepted
    state.trials += 1
    if accepted:
        state.accepted_trials += 1
        state.committed_angle = best.angle_deg
        state.committed_delta = 1 if best.angle_deg > 7.5 else (-1 if best.angle_deg < -7.5 else 0)
        state.commitment_remaining = config.commit_steps
        event["x_after"] = env.x
        event["y_after"] = env.y
        event["time_after"] = env.time
    else:
        env.rollback(len(trial_deltas))
        env.failed_trials += 1
        state.failed_trials += 1
        state.recent_costs = recent_saved
        event["x_after"] = env.x
        event["y_after"] = env.y
        event["time_after"] = env.time
    state.events.append(event)


def _explore_if_due(
    env: NavigationEnv,
    state: PolicyState,
    policy: str,
    config: NavConfig,
) -> None:
    if policy == "local_only" or state.schedule_index >= len(config.periodic_positions):
        return
    next_pos = config.periodic_positions[state.schedule_index]
    while state.schedule_index < len(config.periodic_positions) and env.x > next_pos:
        state.schedule_index += 1
        if state.schedule_index >= len(config.periodic_positions):
            return
        next_pos = config.periodic_positions[state.schedule_index]
    if env.x != next_pos or env.time_slack < config.scan_time:
        return
    state.schedule_index += 1
    slack_before = env.time_slack
    recent_before = _recent_mean(env, state.recent_costs)
    env.spend_scan_time()
    state.refresh_count += 1

    if policy == "local_extra":
        targets = _local_extra_queries(env)
        state.events.append(
            {
                "event": "local_extra",
                "x": env.x,
                "y": env.y,
                "time": env.time,
                "targets": targets,
                "queries": env.queries_used,
            }
        )
        return

    angles, radii = _policy_scan_design(policy, state, config)
    candidates = probe_farfield(env, angles, radii)
    state.angle_history.extend(angles)
    _attempt_excursion(env, state, config, candidates, recent_before, slack_before)


def run_policy(
    terrain: TerrainMap,
    policy: str,
    seed: int,
    config: NavConfig | None = None,
) -> dict[str, Any]:
    if policy not in POLICIES:
        raise ValueError(policy)
    config = config or NavConfig()
    env = NavigationEnv(terrain, config)
    state = initialize_policy(env, policy, seed, config)

    while not env.achieved_goal and env.time_remaining > 0:
        _explore_if_due(env, state, policy, config)
        if env.achieved_goal or env.time_remaining <= 0:
            break

        scored: list[tuple[float, int, float]] = []
        for delta in (-1, 0, 1):
            yy = env.y + delta
            if not (0 <= yy < N_Y):
                continue
            observed = env.observe_if_budget(env.x + 1, yy)
            if observed is None:
                continue
            if state.commitment_remaining > 0:
                penalty = config.turning_penalty * abs(delta - state.committed_delta)
            else:
                penalty = 0.5 * config.turning_penalty * abs(delta - state.previous_delta)
            scored.append((observed + penalty, delta, observed))
        if not scored:
            break
        _, chosen_delta, _ = min(scored, key=lambda item: (item[0], abs(item[1]), item[1]))
        try:
            entered = env.forward(chosen_delta)
        except (RuntimeError, ValueError):
            break
        state.previous_delta = chosen_delta
        state.recent_costs.append(entered)
        if state.commitment_remaining > 0:
            state.commitment_remaining -= 1

    result = env.result()
    result.update(
        {
            "policy": policy,
            "seed": int(seed),
            "refresh_count": state.refresh_count,
            "trials": state.trials,
            "accepted_trials": state.accepted_trials,
            "predicted_eligible": state.predicted_eligible,
            "events_json": __import__("json").dumps(state.events, sort_keys=True),
        }
    )
    return result
