from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from holo_trial.utils import normalize_to_unit_interval


def _normalized_grid(grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(-1.0, 1.0, grid_size, endpoint=False)
    xx, yy = np.meshgrid(axis, axis)
    rr = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx)
    return xx, yy, rr, theta


def _siemens_star(rr: np.ndarray, theta: np.ndarray) -> np.ndarray:
    spokes = 24
    angular_pattern = np.cos(spokes * theta)
    star = (angular_pattern > 0).astype(np.float64)
    mask = rr <= 0.36
    return star * mask


def _concentric_rings(rr: np.ndarray) -> np.ndarray:
    annulus = (rr >= 0.23) & (rr <= 0.62)
    phase = np.cos(30.0 * np.pi * rr)
    rings = (phase > 0).astype(np.float64)
    return rings * annulus


def _stripe_block(
    xx: np.ndarray,
    yy: np.ndarray,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    frequency: float,
    axis: str,
) -> np.ndarray:
    mask = (
        (xx >= x_bounds[0])
        & (xx <= x_bounds[1])
        & (yy >= y_bounds[0])
        & (yy <= y_bounds[1])
    )
    coord = xx if axis == "x" else yy
    stripes = (np.cos(np.pi * frequency * coord) > 0).astype(np.float64)
    return stripes * mask


def generate_synthetic_target(grid_size: int) -> np.ndarray:
    xx, yy, rr, theta = _normalized_grid(grid_size)

    target = np.zeros((grid_size, grid_size), dtype=np.float64)
    target = np.maximum(target, 0.95 * _siemens_star(rr, theta))
    target = np.maximum(target, 0.75 * _concentric_rings(rr))

    top_left = _stripe_block(xx, yy, (-0.92, -0.58), (-0.92, -0.52), frequency=56, axis="x")
    top_right = _stripe_block(xx, yy, (0.56, 0.92), (-0.92, -0.52), frequency=44, axis="y")
    bottom_left = _stripe_block(xx, yy, (-0.92, -0.56), (0.54, 0.92), frequency=34, axis="y")
    bottom_right = _stripe_block(xx, yy, (0.56, 0.92), (0.54, 0.92), frequency=28, axis="x")

    target = np.maximum(target, 0.88 * top_left)
    target = np.maximum(target, 0.84 * top_right)
    target = np.maximum(target, 0.78 * bottom_left)
    target = np.maximum(target, 0.72 * bottom_right)

    cross = (((np.abs(xx) < 0.025) & (rr < 0.72)) | ((np.abs(yy) < 0.025) & (rr < 0.72))).astype(
        np.float64
    )
    target = np.maximum(target, 0.55 * cross)

    target *= (rr <= 0.95).astype(np.float64)
    target = gaussian_filter(target, sigma=0.9)
    return normalize_to_unit_interval(target)

