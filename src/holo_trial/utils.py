from __future__ import annotations

import json
import platform
import random
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def set_random_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def normalize_to_unit_interval(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr - arr.min()
    peak = arr.max()
    if peak <= 0:
        return np.zeros_like(arr)
    return arr / peak


def scale_by_reference_peak(values: np.ndarray, reference_peak: float) -> np.ndarray:
    arr = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    if reference_peak <= 0:
        return np.zeros_like(arr)
    return arr / reference_peak


def wrap_phase_0_2pi(phase: np.ndarray) -> np.ndarray:
    return np.mod(phase, 2.0 * np.pi)


def quantize_phase(phase: np.ndarray, levels: int) -> np.ndarray:
    wrapped = wrap_phase_0_2pi(phase)
    step = 2.0 * np.pi / levels
    indices = np.floor(wrapped / step).astype(np.int64)
    indices = np.clip(indices, 0, levels - 1)
    return indices.astype(np.float64) * step


def quantize_intensity(values: np.ndarray, levels: int, reference_peak: float | None = None) -> np.ndarray:
    arr = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    if reference_peak is None:
        reference_peak = float(arr.max())
    if reference_peak <= 0:
        return np.zeros_like(arr)
    unit = np.clip(arr / reference_peak, 0.0, 1.0)
    quantized = np.round(unit * (levels - 1)) / (levels - 1)
    return quantized * reference_peak


def sample_poisson_measurement(
    raw_intensity: np.ndarray,
    peak_counts: int,
    reference_peak: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if peak_counts <= 0:
        raise ValueError("peak_counts must be positive.")
    signal = np.clip(np.asarray(raw_intensity, dtype=np.float64), 0.0, None)
    if reference_peak <= 0:
        return np.zeros_like(signal)
    counts_scale = peak_counts / reference_peak
    expected_counts = signal * counts_scale
    sampled_counts = rng.poisson(expected_counts)
    return sampled_counts / counts_scale


def save_grayscale_image(values: np.ndarray, path: str | Path) -> None:
    image = (np.clip(normalize_to_unit_interval(values), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(image).save(path)


def package_versions() -> dict[str, str]:
    packages = [
        "numpy",
        "scipy",
        "matplotlib",
        "pandas",
        "imageio",
        "Pillow",
        "PyYAML",
        "pytest",
    ]
    result: dict[str, str] = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result


def write_run_metadata(
    path: str | Path,
    config: dict[str, object],
    runtime_seconds: float,
    effective_settings: dict[str, object] | None = None,
) -> None:
    payload = {
        "config": config,
        "effective_settings": effective_settings or {},
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "package_versions": package_versions(),
        "runtime_seconds": runtime_seconds,
        "run_timestamp_epoch": time.time(),
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ensure_files_exist(paths: Iterable[str | Path], step_name: str) -> None:
    missing = [str(Path(path)) for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"{step_name} did not create required files: {missing}")
