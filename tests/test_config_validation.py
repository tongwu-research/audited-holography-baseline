from __future__ import annotations

import pytest

from holo_trial.config import PipelineConfig


def test_config_requires_ablation_count_to_be_present_in_poisson_sweep() -> None:
    with pytest.raises(ValueError, match="ablation_poisson_peak_count"):
        PipelineConfig(
            seed=1234,
            grid_size=64,
            wavelength_m=5.32e-7,
            pixel_pitch_m=8.0e-6,
            propagation_distance_m=0.5,
            gs_iterations=8,
            poisson_peak_counts=[64, 128],
            ablation_poisson_peak_count=256,
            phase_quantization_levels=256,
            sensor_intensity_quantization_levels=256,
            axial_mismatch_scale=1.05,
            combined_peak_count=256,
            use_spectral_guard=True,
            pad_factor=2,
            gif_num_frames=5,
            gif_distance_min_m=0.47,
            gif_distance_max_m=0.53,
        )
