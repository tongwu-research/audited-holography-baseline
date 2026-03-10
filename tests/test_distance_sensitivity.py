from __future__ import annotations

import numpy as np

from holo_trial.propagation import field_to_intensity, propagate_asm


def test_localized_field_changes_with_propagation_distance() -> None:
    grid_size = 96
    axis = np.linspace(-1.0, 1.0, grid_size, endpoint=False)
    xx, yy = np.meshgrid(axis, axis)
    field = np.exp(-(xx**2 + yy**2) / 0.05).astype(np.complex128)

    near = field_to_intensity(
        propagate_asm(
            field,
            wavelength_m=5.32e-7,
            pixel_pitch_m=8.0e-6,
            distance_m=0.10,
            direction="forward",
            use_spectral_guard=False,
            pad_factor=1,
        )
    )
    far = field_to_intensity(
        propagate_asm(
            field,
            wavelength_m=5.32e-7,
            pixel_pitch_m=8.0e-6,
            distance_m=0.40,
            direction="forward",
            use_spectral_guard=False,
            pad_factor=1,
        )
    )

    relative_change = np.linalg.norm(far - near) / np.linalg.norm(near)
    assert relative_change > 1e-3
