from __future__ import annotations

import numpy as np

from holo_trial.propagation import field_to_intensity, propagate_asm


def test_energy_is_conserved_for_same_window_unguarded_propagation() -> None:
    grid_size = 128
    axis = np.linspace(-1.0, 1.0, grid_size, endpoint=False)
    xx, yy = np.meshgrid(axis, axis)
    field = np.exp(-(xx**2 + yy**2) / 0.08).astype(np.complex128)

    propagated = propagate_asm(
        field,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.35,
        direction="forward",
        use_spectral_guard=False,
        pad_factor=1,
    )

    energy_in = field_to_intensity(field).sum()
    energy_out = field_to_intensity(propagated).sum()
    relative_drift = abs(energy_out - energy_in) / energy_in
    assert relative_drift < 1e-12
