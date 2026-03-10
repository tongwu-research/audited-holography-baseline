from __future__ import annotations

import numpy as np

from holo_trial.propagation import propagate_asm


def test_plane_wave_stays_plane_wave_like_without_spectral_guard() -> None:
    field = np.ones((128, 128), dtype=np.complex128)
    propagated = propagate_asm(
        field,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.4,
        direction="forward",
        use_spectral_guard=False,
        pad_factor=1,
    )

    amplitude = np.abs(propagated)
    phase = np.angle(propagated)
    assert amplitude.std() < 1e-12
    assert phase.std() < 1e-12
