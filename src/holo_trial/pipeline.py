from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from holo_trial.config import PipelineConfig
from holo_trial.gs import gerchberg_saxton_phase_only
from holo_trial.metrics import compute_metrics
from holo_trial.propagation import field_to_intensity, field_to_phase, propagate_asm
from holo_trial.target import generate_synthetic_target
from holo_trial.utils import (
    ensure_dir,
    ensure_files_exist,
    quantize_intensity,
    quantize_phase,
    save_grayscale_image,
    sample_poisson_measurement,
    scale_by_reference_peak,
    set_random_seed,
    write_run_metadata,
)
from holo_trial.visualization import (
    save_ablation_grid,
    save_error_heatmaps,
    save_sweep_gif,
    save_intensity_figure,
    save_metric_curves,
    save_phase_figure,
    save_summary_figure,
)


@dataclass
class RunSummary:
    runtime_seconds: float


def _save_array_bundle(path: Path, bundle: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **bundle)


def _metric_row(
    condition: str,
    target: np.ndarray,
    image: np.ndarray,
    estimate_scale: float,
) -> dict[str, float | str]:
    metrics = compute_metrics(target, image, reference_scale=1.0, estimate_scale=estimate_scale)
    return {"condition": condition, **metrics}


def run_pipeline(config: PipelineConfig, repo_root: Path) -> RunSummary:
    start_time = time.perf_counter()
    results_dir = ensure_dir(repo_root / "results")
    ensure_dir(repo_root / "report")
    use_spectral_guard = config.use_spectral_guard
    pad_factor = config.pad_factor

    rng = set_random_seed(config.seed)

    target = generate_synthetic_target(config.grid_size)
    target_path = results_dir / "target_image.png"
    save_grayscale_image(target, target_path)
    ensure_files_exist([target_path], "Synthetic target generation")

    hologram_phase, gs_history = gerchberg_saxton_phase_only(
        target_intensity=target,
        wavelength_m=config.wavelength_m,
        pixel_pitch_m=config.pixel_pitch_m,
        distance_m=config.propagation_distance_m,
        iterations=config.gs_iterations,
        rng=rng,
        use_spectral_guard=use_spectral_guard,
        pad_factor=pad_factor,
    )
    slm_field = np.exp(1j * hologram_phase)
    clean_field = propagate_asm(
        slm_field,
        wavelength_m=config.wavelength_m,
        pixel_pitch_m=config.pixel_pitch_m,
        distance_m=config.propagation_distance_m,
        direction="forward",
        use_spectral_guard=use_spectral_guard,
        pad_factor=pad_factor,
    )
    clean_intensity_raw = field_to_intensity(clean_field)
    clean_reference_peak = float(clean_intensity_raw.max())
    clean_intensity = scale_by_reference_peak(clean_intensity_raw, clean_reference_peak)
    clean_phase = field_to_phase(clean_field)

    hologram_phase_path = results_dir / "hologram_phase.png"
    clean_intensity_path = results_dir / "reconstruction_clean_intensity.png"
    clean_phase_path = results_dir / "reconstruction_clean_phase.png"
    save_phase_figure(hologram_phase, hologram_phase_path, "Clean phase hologram")
    save_intensity_figure(clean_intensity, clean_intensity_path, "Clean reconstructed intensity")
    save_phase_figure(clean_phase, clean_phase_path, "Clean reconstructed phase")
    ensure_files_exist(
        [hologram_phase_path, clean_intensity_path, clean_phase_path],
        "Clean propagation",
    )

    distances = np.linspace(
        config.gif_distance_min_m,
        config.gif_distance_max_m,
        config.gif_num_frames,
    )
    sweep_frames = []
    for distance in distances:
        field = propagate_asm(
            slm_field,
            wavelength_m=config.wavelength_m,
            pixel_pitch_m=config.pixel_pitch_m,
            distance_m=float(distance),
            direction="forward",
            use_spectral_guard=use_spectral_guard,
            pad_factor=pad_factor,
        )
        sweep_frames.append(scale_by_reference_peak(field_to_intensity(field), clean_reference_peak))

    gif_path = results_dir / "propagation_sweep.gif"
    strip = save_sweep_gif(
        frames=sweep_frames,
        gif_path=gif_path,
        duration_seconds=0.12,
    )
    ensure_files_exist([gif_path], "Propagation sweep")

    noise_records: list[dict[str, float | str]] = []
    poisson_images_raw: dict[int, np.ndarray] = {}
    poisson_images_display: dict[int, np.ndarray] = {}
    noise_metrics = {"psnr": [], "ssim": [], "nrmse": []}

    for peak in config.poisson_peak_counts:
        noisy_raw = sample_poisson_measurement(
            clean_intensity_raw,
            peak_counts=peak,
            reference_peak=clean_reference_peak,
            rng=rng,
        )
        noisy_display = scale_by_reference_peak(noisy_raw, clean_reference_peak)
        poisson_images_raw[peak] = noisy_raw
        poisson_images_display[peak] = noisy_display
        record = _metric_row(
            f"poisson_{peak}",
            target,
            noisy_raw,
            estimate_scale=clean_reference_peak,
        )
        record["peak_counts"] = peak
        noise_records.append(record)
        for metric_name in noise_metrics:
            noise_metrics[metric_name].append(float(record[metric_name]))

    metrics_vs_noise_df = pd.DataFrame(noise_records)
    metrics_vs_noise_path = results_dir / "metrics_vs_noise.csv"
    metrics_vs_noise_df.to_csv(metrics_vs_noise_path, index=False)
    ensure_files_exist([metrics_vs_noise_path], "Poisson robustness sweep")

    quantized_phase = quantize_phase(hologram_phase, levels=config.phase_quantization_levels)
    phase8_field = np.exp(1j * quantized_phase)
    phase8_intensity_raw = field_to_intensity(
        propagate_asm(
            phase8_field,
            wavelength_m=config.wavelength_m,
            pixel_pitch_m=config.pixel_pitch_m,
            distance_m=config.propagation_distance_m,
            direction="forward",
            use_spectral_guard=use_spectral_guard,
            pad_factor=pad_factor,
        )
    )
    phase8_intensity = scale_by_reference_peak(phase8_intensity_raw, clean_reference_peak)
    phase8_hologram_path = results_dir / "hologram_phase_8bit.png"
    save_phase_figure(quantized_phase, phase8_hologram_path, "8-bit phase hologram")

    mismatch_distance = config.propagation_distance_m * config.axial_mismatch_scale
    mismatch_intensity_raw = field_to_intensity(
        propagate_asm(
            slm_field,
            wavelength_m=config.wavelength_m,
            pixel_pitch_m=config.pixel_pitch_m,
            distance_m=mismatch_distance,
            direction="forward",
            use_spectral_guard=use_spectral_guard,
            pad_factor=pad_factor,
        )
    )
    mismatch_intensity = scale_by_reference_peak(mismatch_intensity_raw, clean_reference_peak)

    combined_intensity_raw = sample_poisson_measurement(
        field_to_intensity(
            propagate_asm(
                phase8_field,
                wavelength_m=config.wavelength_m,
                pixel_pitch_m=config.pixel_pitch_m,
                distance_m=mismatch_distance,
                direction="forward",
                use_spectral_guard=use_spectral_guard,
                pad_factor=pad_factor,
            )
        ),
        peak_counts=config.combined_peak_count,
        reference_peak=clean_reference_peak,
        rng=rng,
    )
    combined_intensity = scale_by_reference_peak(combined_intensity_raw, clean_reference_peak)

    sensor_intensity_8bit_raw = quantize_intensity(
        clean_intensity_raw,
        levels=config.sensor_intensity_quantization_levels,
        reference_peak=clean_reference_peak,
    )
    sensor_intensity_8bit = scale_by_reference_peak(sensor_intensity_8bit_raw, clean_reference_peak)

    ablation_records = [
        _metric_row("clean", target, clean_intensity_raw, estimate_scale=clean_reference_peak),
        _metric_row(
            f"poisson_{config.ablation_poisson_peak_count}",
            target,
            poisson_images_raw[config.ablation_poisson_peak_count],
            estimate_scale=clean_reference_peak,
        ),
        _metric_row(
            "phase_8bit",
            target,
            phase8_intensity_raw,
            estimate_scale=clean_reference_peak,
        ),
        _metric_row(
            "axial_mismatch_5pct",
            target,
            mismatch_intensity_raw,
            estimate_scale=clean_reference_peak,
        ),
        _metric_row("combined", target, combined_intensity_raw, estimate_scale=clean_reference_peak),
        _metric_row(
            "sensor_intensity_8bit",
            target,
            sensor_intensity_8bit_raw,
            estimate_scale=clean_reference_peak,
        ),
    ]

    ablation_df = pd.DataFrame(ablation_records)
    ablation_path = results_dir / "ablation_metrics.csv"
    ablation_df.to_csv(ablation_path, index=False)

    summary_df = ablation_df.copy()
    summary_df["label"] = [
        "Clean",
        f"Poisson ({config.ablation_poisson_peak_count} peak counts)",
        "Phase 8-bit",
        "Axial mismatch (+5%)",
        "Combined",
        "Sensor intensity 8-bit",
    ]
    summary_path = results_dir / "summary_table.csv"
    summary_df[
        [
            "label",
            "condition",
            "psnr",
            "ssim",
            "nrmse",
            "mse",
            "pearson_corr",
            "cosine_similarity",
            "window_energy_ratio",
            "display_psnr",
            "display_ssim",
        ]
    ].to_csv(summary_path, index=False)

    save_summary_figure(
        target=target,
        hologram_phase=hologram_phase,
        clean_intensity=clean_intensity,
        clean_phase=clean_phase,
        z_strip=strip,
        phase8_intensity=phase8_intensity,
        path=results_dir / "fig_summary_main.png",
    )
    save_ablation_grid(
        images=[
            ("Target", target),
            ("Clean", clean_intensity),
            (
                f"Poisson ({config.ablation_poisson_peak_count} counts)",
                poisson_images_display[config.ablation_poisson_peak_count],
            ),
            ("Phase 8-bit", phase8_intensity),
            ("Axial mismatch (+5%)", mismatch_intensity),
            ("Combined", combined_intensity),
        ],
        path=results_dir / "fig_ablation_grid.png",
    )
    save_error_heatmaps(
        heatmaps=[
            (
                f"Poisson ({config.ablation_poisson_peak_count} counts)",
                np.abs(poisson_images_display[config.ablation_poisson_peak_count] - target),
            ),
            ("Phase 8-bit", np.abs(phase8_intensity - target)),
            ("Axial mismatch (+5%)", np.abs(mismatch_intensity - target)),
            ("Combined", np.abs(combined_intensity - target)),
        ],
        path=results_dir / "fig_error_heatmaps.png",
    )
    reference_lines = {
        "Clean": ablation_records[0],
        "Phase 8-bit": ablation_records[2],
        "Mismatch": ablation_records[3],
        "Combined": ablation_records[4],
    }
    save_metric_curves(
        noise_levels=config.poisson_peak_counts,
        noise_metrics=noise_metrics,
        reference_lines=reference_lines,
        path=results_dir / "fig_metric_curves.png",
    )

    important_outputs = [
        results_dir / "fig_summary_main.png",
        results_dir / "fig_ablation_grid.png",
        results_dir / "fig_metric_curves.png",
        results_dir / "fig_error_heatmaps.png",
        gif_path,
        ablation_path,
        summary_path,
        phase8_hologram_path,
    ]
    ensure_files_exist(important_outputs, "Visualization and tabulation")

    gs_history_path = results_dir / "gs_history.csv"
    pd.DataFrame(gs_history).to_csv(gs_history_path, index=False)
    raw_bundle_path = results_dir / "raw_arrays.npz"
    _save_array_bundle(
        raw_bundle_path,
        {
            "target": target,
            "clean_intensity": clean_intensity,
            "clean_intensity_raw": clean_intensity_raw,
            "clean_phase": clean_phase,
            "clean_reference_peak": np.array([clean_reference_peak], dtype=np.float64),
            f"poisson_{config.ablation_poisson_peak_count}": poisson_images_display[
                config.ablation_poisson_peak_count
            ],
            f"poisson_{config.ablation_poisson_peak_count}_raw": poisson_images_raw[
                config.ablation_poisson_peak_count
            ],
            "phase_8bit": phase8_intensity,
            "phase_8bit_raw": phase8_intensity_raw,
            "axial_mismatch_5pct": mismatch_intensity,
            "axial_mismatch_5pct_raw": mismatch_intensity_raw,
            "combined": combined_intensity,
            "combined_raw": combined_intensity_raw,
            "sensor_intensity_8bit": sensor_intensity_8bit,
            "sensor_intensity_8bit_raw": sensor_intensity_8bit_raw,
        },
    )

    runtime_seconds = time.perf_counter() - start_time
    write_run_metadata(
        path=results_dir / "run_metadata.json",
        config=config.to_dict(),
        runtime_seconds=runtime_seconds,
        effective_settings={
            "crop_output": True,
            "poisson_reference_peak": "clean_reconstruction_peak",
            "source_constraint": "unit_amplitude_phase_only",
            "image_constraint": "target_amplitude",
        },
    )
    ensure_files_exist(
        [results_dir / "run_metadata.json", gs_history_path, raw_bundle_path],
        "Metadata export",
    )

    return RunSummary(runtime_seconds=runtime_seconds)
