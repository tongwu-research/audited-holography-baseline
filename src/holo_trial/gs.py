from __future__ import annotations

import numpy as np

from holo_trial.propagation import field_to_intensity, propagate_asm
from holo_trial.utils import normalize_to_unit_interval, wrap_phase_0_2pi


def _scaled_amplitude_residual(image_field: np.ndarray, target_amplitude: np.ndarray) -> tuple[float, float]:
    amplitude = np.abs(image_field).ravel()
    target = target_amplitude.ravel()
    denom = float(np.dot(amplitude, amplitude))
    if denom <= 1e-15:
        alpha = 0.0
    else:
        alpha = float(np.dot(amplitude, target) / denom)
    residual = float(np.mean((alpha * amplitude - target) ** 2))
    return residual, alpha


def gerchberg_saxton_phase_only(
    target_intensity: np.ndarray,
    wavelength_m: float,
    pixel_pitch_m: float,
    distance_m: float,
    iterations: int,
    rng: np.random.Generator,
    use_spectral_guard: bool = True,
    pad_factor: int = 2,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    target_amp = np.sqrt(normalize_to_unit_interval(target_intensity))
    source_field = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=target_amp.shape))
    history: list[dict[str, float]] = []

    for iteration in range(iterations):
        image_field = propagate_asm(
            source_field,
            wavelength_m=wavelength_m,
            pixel_pitch_m=pixel_pitch_m,
            distance_m=distance_m,
            direction="forward",
            use_spectral_guard=use_spectral_guard,
            pad_factor=pad_factor,
        )
        amplitude_residual, amplitude_scale = _scaled_amplitude_residual(image_field, target_amp)
        image_intensity = normalize_to_unit_interval(field_to_intensity(image_field))
        history.append(
            {
                "iteration": float(iteration + 1),
                "scaled_amplitude_mse": amplitude_residual,
                "display_mse": float(np.mean((image_intensity - target_intensity) ** 2)),
                "amplitude_scale": amplitude_scale,
            }
        )
        image_field = target_amp * np.exp(1j * np.angle(image_field))
        source_back = propagate_asm(
            image_field,
            wavelength_m=wavelength_m,
            pixel_pitch_m=pixel_pitch_m,
            distance_m=distance_m,
            direction="backward",
            use_spectral_guard=use_spectral_guard,
            pad_factor=pad_factor,
        )
        source_field = np.exp(1j * np.angle(source_back))

    final_phase = wrap_phase_0_2pi(np.angle(source_field))
    return final_phase, history
