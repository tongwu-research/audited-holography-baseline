from __future__ import annotations

import numpy as np

from holo_trial.gs import gerchberg_saxton_phase_only
from holo_trial.propagation import field_to_intensity, propagate_asm
from holo_trial.target import generate_synthetic_target


def _amplitude_residual(field: np.ndarray, target_intensity: np.ndarray) -> float:
    target_amplitude = np.sqrt(target_intensity)
    amplitude = np.abs(field).ravel()
    target = target_amplitude.ravel()
    scale = float(np.dot(amplitude, target) / max(np.dot(amplitude, amplitude), 1e-12))
    return float(np.mean((scale * amplitude - target) ** 2))


def test_gs_improves_image_plane_amplitude_match_over_random_initialization() -> None:
    target = generate_synthetic_target(96)
    rng = np.random.default_rng(123)

    random_source = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=target.shape))
    random_image = propagate_asm(
        random_source,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.5,
        direction="forward",
    )
    random_residual = _amplitude_residual(random_image, target)

    solved_phase, history = gerchberg_saxton_phase_only(
        target_intensity=target,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.5,
        iterations=30,
        rng=np.random.default_rng(123),
    )
    solved_image = propagate_asm(
        np.exp(1j * solved_phase),
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.5,
        direction="forward",
    )
    solved_residual = _amplitude_residual(solved_image, target)

    assert history[-1]["scaled_amplitude_mse"] <= history[0]["scaled_amplitude_mse"]
    assert solved_residual < random_residual
    assert field_to_intensity(solved_image).max() > 0.0
