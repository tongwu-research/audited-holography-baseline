from __future__ import annotations

import numpy as np
import pandas as pd

from holo_trial.config import PipelineConfig
from holo_trial.gs import gerchberg_saxton_phase_only
from holo_trial.pipeline import run_pipeline
from holo_trial.target import generate_synthetic_target


def test_same_seed_reproduces_identical_gs_solution() -> None:
    target = generate_synthetic_target(80)
    phase_a, history_a = gerchberg_saxton_phase_only(
        target_intensity=target,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.5,
        iterations=20,
        rng=np.random.default_rng(1234),
    )
    phase_b, history_b = gerchberg_saxton_phase_only(
        target_intensity=target,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        distance_m=0.5,
        iterations=20,
        rng=np.random.default_rng(1234),
    )

    assert np.allclose(phase_a, phase_b)
    assert history_a == history_b


def test_small_pipeline_run_is_deterministic(tmp_path) -> None:
    config = PipelineConfig(
        seed=1234,
        grid_size=64,
        wavelength_m=5.32e-7,
        pixel_pitch_m=8.0e-6,
        propagation_distance_m=0.5,
        gs_iterations=8,
        poisson_peak_counts=[64, 256],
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

    repo_a = tmp_path / "run_a"
    repo_b = tmp_path / "run_b"
    repo_a.mkdir()
    repo_b.mkdir()

    run_pipeline(config=config, repo_root=repo_a)
    run_pipeline(config=config, repo_root=repo_b)

    metrics_a = pd.read_csv(repo_a / "results" / "ablation_metrics.csv")
    metrics_b = pd.read_csv(repo_b / "results" / "ablation_metrics.csv")
    assert metrics_a.equals(metrics_b)

    arrays_a = np.load(repo_a / "results" / "raw_arrays.npz")
    arrays_b = np.load(repo_b / "results" / "raw_arrays.npz")
    for key in ["clean_intensity_raw", "phase_8bit_raw", "combined_raw"]:
        assert np.allclose(arrays_a[key], arrays_b[key])
