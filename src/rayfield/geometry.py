from __future__ import annotations

import math

import numpy as np


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-14):
        raise ValueError("zero direction encountered")
    return matrix / norms


def direction_frame(
    dim: int, n_directions: int, method: str, rng: np.random.Generator
) -> np.ndarray:
    """Return rows d_i on S^(dim-1)."""
    if n_directions < 1:
        raise ValueError("n_directions must be positive")
    if method == "gaussian":
        return _normalize_rows(rng.standard_normal((n_directions, dim)))
    if method == "antipodal":
        if n_directions % 2 != 0:
            raise ValueError("antipodal frame requires even n_directions")
        half = _normalize_rows(rng.standard_normal((n_directions // 2, dim)))
        return np.vstack((half, -half))
    if method == "orthogonal_antipodal":
        if n_directions != 2 * dim:
            raise ValueError("orthogonal_antipodal requires n_directions == 2 * dim")
        a = rng.standard_normal((dim, dim))
        q, r = np.linalg.qr(a)
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        q = q * signs
        return np.vstack((q.T, -q.T))
    raise ValueError(f"unknown direction method: {method}")


def frame_statistics(directions: np.ndarray, rank_tol: float = 1e-10) -> dict[str, float]:
    """Eigen-statistics of the first-order frame operator S = sum_i d_i d_i^T."""
    directions = np.asarray(directions, dtype=float)
    n_dirs, dim = directions.shape
    operator = directions.T @ directions
    eigenvalues = np.linalg.eigvalsh(operator)
    lambda_min = float(eigenvalues[0])
    lambda_max = float(eigenvalues[-1])
    rank = int(np.sum(eigenvalues > rank_tol * max(lambda_max, 1.0)))
    if lambda_min > 0.0:
        condition = lambda_max / lambda_min
    else:
        condition = float("inf")
    trace = float(np.trace(operator))
    effective_rank = float(trace * trace / np.sum(operator * operator))
    return {
        "n_directions": int(n_dirs),
        "dim": int(dim),
        "ratio_N_over_d": float(n_dirs / dim),
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "condition_number": float(condition),
        "rank": rank,
        "full_rank": bool(rank == dim),
        "effective_rank": effective_rank,
        "trace": trace,
    }


def gradient_noise_mse(
    directions: np.ndarray,
    noise_variance: float = 1.0,
    rank_tol: float = 1e-10,
) -> float:
    """MSE of the minimum-norm frame estimator from noisy directional derivatives.

    Observation model: y_i = d_i^T g + eps_i, E[eps eps^T] = sigma^2 I.
    Estimator: g_hat = S^+ sum_i y_i d_i, S = sum_i d_i d_i^T.
    Expected squared error is sigma^2 trace(S^+).
    """
    directions = np.asarray(directions, dtype=float)
    operator = directions.T @ directions
    eigenvalues, eigenvectors = np.linalg.eigh(operator)
    cutoff = rank_tol * max(float(np.max(eigenvalues)), 1.0)
    inverse = np.where(eigenvalues > cutoff, 1.0 / np.maximum(eigenvalues, cutoff), 0.0)
    mse = float(noise_variance * np.sum(inverse))
    return mse if np.all(eigenvalues > cutoff) else float("inf")


def monte_carlo_covering_radius(
    directions: np.ndarray,
    rng: np.random.Generator,
    n_probes: int = 3000,
    batch_size: int = 512,
) -> dict[str, float]:
    """Estimate projective covering radius rho(D)."""
    directions = np.asarray(directions, dtype=float)
    dim = directions.shape[1]
    min_correlations = np.empty(n_probes, dtype=float)
    offset = 0
    while offset < n_probes:
        size = min(batch_size, n_probes - offset)
        probes = _normalize_rows(rng.standard_normal((size, dim)))
        correlations = np.abs(probes @ directions.T)
        min_correlations[offset : offset + size] = correlations.max(axis=1)
        offset += size
    angles = np.arccos(np.clip(min_correlations, -1.0, 1.0))
    return {
        "covering_radius_mean": float(np.mean(angles)),
        "covering_radius_std": float(np.std(angles)),
        "covering_radius_p95": float(np.quantile(angles, 0.95)),
        "mean_best_abs_correlation": float(np.mean(min_correlations)),
    }


def theoretical_random_frame_gradient_mse(dim: int, n_directions: int) -> float:
    """Reference scale from an isotropic Gaussian frame; valid for N > d + 1."""
    if n_directions <= dim + 1:
        return float("inf")
    return float(dim / (n_directions - dim - 1))


def angular_separation_proxy(dim: int, n_directions: int) -> float:
    """Scale N^(-1/(d-1)); not a universal constant, useful only as a reference."""
    if dim == 1:
        return math.pi / max(n_directions, 1)
    return float(n_directions ** (-1.0 / (dim - 1)))
