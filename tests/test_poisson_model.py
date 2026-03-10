from __future__ import annotations

import numpy as np


def _normalized_space_poisson(raw_intensity: np.ndarray, peak_counts: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    display = raw_intensity / raw_intensity.max()
    return rng.poisson(display * peak_counts) / peak_counts


def _count_space_poisson(raw_intensity: np.ndarray, peak_counts: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = peak_counts / raw_intensity.max()
    return rng.poisson(raw_intensity * scale) / scale


def test_normalized_space_poisson_is_only_a_convenience_model() -> None:
    raw_intensity = np.array(
        [
            [0.02, 0.07, 0.1],
            [0.25, 0.4, 0.55],
            [0.8, 1.2, 3.0],
        ],
        dtype=np.float64,
    )
    normalized_model = _normalized_space_poisson(raw_intensity, peak_counts=128, seed=5)
    count_model = _count_space_poisson(raw_intensity, peak_counts=128, seed=5)

    difference = np.mean(np.abs(normalized_model - count_model))
    assert difference > 1e-3
