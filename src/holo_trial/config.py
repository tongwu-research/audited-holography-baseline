from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    grid_size: int
    wavelength_m: float
    pixel_pitch_m: float
    propagation_distance_m: float
    gs_iterations: int
    poisson_peak_counts: list[int]
    ablation_poisson_peak_count: int
    phase_quantization_levels: int
    sensor_intensity_quantization_levels: int
    axial_mismatch_scale: float
    combined_peak_count: int
    use_spectral_guard: bool
    pad_factor: int
    gif_num_frames: int
    gif_distance_min_m: float
    gif_distance_max_m: float

    def __post_init__(self) -> None:
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive.")
        if self.wavelength_m <= 0.0:
            raise ValueError("wavelength_m must be positive.")
        if self.pixel_pitch_m <= 0.0:
            raise ValueError("pixel_pitch_m must be positive.")
        if self.propagation_distance_m <= 0.0:
            raise ValueError("propagation_distance_m must be positive.")
        if self.gs_iterations <= 0:
            raise ValueError("gs_iterations must be positive.")
        if not self.poisson_peak_counts:
            raise ValueError("poisson_peak_counts must not be empty.")
        if any(count <= 0 for count in self.poisson_peak_counts):
            raise ValueError("poisson_peak_counts must contain only positive values.")
        if self.ablation_poisson_peak_count not in self.poisson_peak_counts:
            raise ValueError("ablation_poisson_peak_count must be present in poisson_peak_counts.")
        if self.phase_quantization_levels < 2:
            raise ValueError("phase_quantization_levels must be at least 2.")
        if self.sensor_intensity_quantization_levels < 2:
            raise ValueError("sensor_intensity_quantization_levels must be at least 2.")
        if self.axial_mismatch_scale <= 0.0:
            raise ValueError("axial_mismatch_scale must be positive.")
        if self.combined_peak_count <= 0:
            raise ValueError("combined_peak_count must be positive.")
        if self.pad_factor < 1:
            raise ValueError("pad_factor must be at least 1.")
        if self.gif_num_frames < 1:
            raise ValueError("gif_num_frames must be at least 1.")
        if self.gif_distance_max_m < self.gif_distance_min_m:
            raise ValueError("gif_distance_max_m must be greater than or equal to gif_distance_min_m.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(config_path: str | Path) -> PipelineConfig:
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PipelineConfig(**data)
