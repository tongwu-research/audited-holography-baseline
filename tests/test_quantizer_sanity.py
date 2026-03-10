from __future__ import annotations

import numpy as np

from holo_trial.utils import quantize_phase


def test_phase_quantizer_uses_uniform_steps_without_emitting_2pi() -> None:
    levels = 16
    phase = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    quantized = quantize_phase(phase, levels=levels)

    unique_levels = np.unique(np.round(quantized, decimals=12))
    expected_step = 2.0 * np.pi / levels
    observed_steps = np.diff(unique_levels)

    assert len(unique_levels) == levels
    assert np.allclose(observed_steps, expected_step, atol=1e-10)
    assert np.max(quantized) < 2.0 * np.pi


def test_phase_quantizer_wraps_upper_endpoint_into_zero_bin() -> None:
    levels = 8
    quantized = quantize_phase(np.array([0.0, 2.0 * np.pi]), levels=levels)
    assert np.isclose(quantized[0], quantized[1])
