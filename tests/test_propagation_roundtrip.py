from __future__ import annotations

import numpy as np

from holo_trial.propagation import propagate_asm


def test_forward_backward_roundtrip_without_spectral_guard_recovers_field() -> None:
    grid_size = 96
    axis = np.linspace(-1.0, 1.0, grid_size, endpoint=False)
    xx, yy = np.meshgrid(axis, axis)
    amplitude = np.exp(-(xx**2 + yy**2) / 0.12)
    phase = 0.35 * np.sin(3.0 * xx) + 0.2 * np.cos(4.0 * yy)
    field = amplitude * np.exp(1j * phase)

    propagated = propagate_asm(
        field,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.25,
        direction="forward",
        use_spectral_guard=False,
        pad_factor=1,
    )
    recovered = propagate_asm(
        propagated,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.25,
        direction="backward",
        use_spectral_guard=False,
        pad_factor=1,
    )

    relative_error = np.linalg.norm(recovered - field) / np.linalg.norm(field)
    assert relative_error < 1e-10
