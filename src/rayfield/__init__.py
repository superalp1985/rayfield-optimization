"""Mathematical tools for multiscale directional sensing and budgeted exploration."""

from .geometry import (
    direction_frame,
    frame_statistics,
    gradient_noise_mse,
    monte_carlo_covering_radius,
)
from .tail import gain_tail_statistics, hit_probability

__all__ = [
    "direction_frame",
    "frame_statistics",
    "gradient_noise_mse",
    "monte_carlo_covering_radius",
    "gain_tail_statistics",
    "hit_probability",
]
