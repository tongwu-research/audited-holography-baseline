from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from holo_trial.utils import normalize_to_unit_interval


def _fixed_scale_arrays(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)

    if reference_scale is None:
        reference_scale = float(np.max(ref))
    if estimate_scale is None:
        estimate_scale = float(reference_scale)

    if reference_scale <= 0:
        ref_scaled = np.zeros_like(ref)
    else:
        ref_scaled = ref / reference_scale
    if estimate_scale <= 0:
        est_scaled = np.zeros_like(est)
    else:
        est_scaled = est / estimate_scale
    return ref_scaled, est_scaled


def _independent_scale_arrays(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return normalize_to_unit_interval(reference), normalize_to_unit_interval(estimate)


def _mse_from_arrays(reference: np.ndarray, estimate: np.ndarray) -> float:
    return float(np.mean((reference - estimate) ** 2))


def mse(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
) -> float:
    ref, est = _fixed_scale_arrays(reference, estimate, reference_scale, estimate_scale)
    return _mse_from_arrays(ref, est)


def nrmse(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
) -> float:
    return float(np.sqrt(mse(reference, estimate, reference_scale, estimate_scale)))


def psnr(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
    data_range: float = 1.0,
) -> float:
    err = mse(reference, estimate, reference_scale, estimate_scale)
    if err <= 1e-15:
        return float("inf")
    return float(10.0 * np.log10((data_range**2) / err))


def ssim(
    reference: np.ndarray,
    estimate: np.ndarray,
    sigma: float = 1.5,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
    data_range: float = 1.0,
) -> float:
    ref, est = _fixed_scale_arrays(reference, estimate, reference_scale, estimate_scale)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_ref = gaussian_filter(ref, sigma=sigma)
    mu_est = gaussian_filter(est, sigma=sigma)

    sigma_ref = gaussian_filter(ref * ref, sigma=sigma) - mu_ref**2
    sigma_est = gaussian_filter(est * est, sigma=sigma) - mu_est**2
    sigma_cross = gaussian_filter(ref * est, sigma=sigma) - mu_ref * mu_est

    numerator = (2.0 * mu_ref * mu_est + c1) * (2.0 * sigma_cross + c2)
    denominator = (mu_ref**2 + mu_est**2 + c1) * (sigma_ref + sigma_est + c2)
    score = numerator / np.maximum(denominator, 1e-12)
    return float(np.mean(score))


def pearson_corr(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
) -> float:
    ref, est = _fixed_scale_arrays(reference, estimate, reference_scale, estimate_scale)
    ref_flat = ref.ravel() - ref.mean()
    est_flat = est.ravel() - est.mean()
    denom = np.linalg.norm(ref_flat) * np.linalg.norm(est_flat)
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(ref_flat, est_flat) / denom)


def cosine_similarity(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
) -> float:
    ref, est = _fixed_scale_arrays(reference, estimate, reference_scale, estimate_scale)
    ref_flat = ref.ravel()
    est_flat = est.ravel()
    denom = np.linalg.norm(ref_flat) * np.linalg.norm(est_flat)
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(ref_flat, est_flat) / denom)


def window_energy_ratio(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
) -> float:
    ref, est = _fixed_scale_arrays(reference, estimate, reference_scale, estimate_scale)
    denom = float(np.sum(ref))
    if abs(denom) <= 1e-15:
        return 0.0
    return float(np.sum(est) / denom)


def compute_metrics(
    reference: np.ndarray,
    estimate: np.ndarray,
    reference_scale: float | None = None,
    estimate_scale: float | None = None,
) -> dict[str, float]:
    ref_disp, est_disp = _independent_scale_arrays(reference, estimate)
    return {
        "psnr": psnr(reference, estimate, reference_scale, estimate_scale),
        "ssim": ssim(reference, estimate, reference_scale=reference_scale, estimate_scale=estimate_scale),
        "nrmse": nrmse(reference, estimate, reference_scale, estimate_scale),
        "mse": mse(reference, estimate, reference_scale, estimate_scale),
        "pearson_corr": pearson_corr(reference, estimate, reference_scale, estimate_scale),
        "cosine_similarity": cosine_similarity(reference, estimate, reference_scale, estimate_scale),
        "window_energy_ratio": window_energy_ratio(reference, estimate, reference_scale, estimate_scale),
        "display_psnr": psnr(ref_disp, est_disp, reference_scale=1.0, estimate_scale=1.0),
        "display_ssim": ssim(ref_disp, est_disp, reference_scale=1.0, estimate_scale=1.0),
        "display_nrmse": nrmse(ref_disp, est_disp, reference_scale=1.0, estimate_scale=1.0),
        "display_mse": _mse_from_arrays(ref_disp, est_disp),
    }
