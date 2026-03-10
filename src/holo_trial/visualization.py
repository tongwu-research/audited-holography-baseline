from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 220,
        "font.family": "STIXGeneral",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
)


def save_phase_figure(phase: np.ndarray, path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    im = ax.imshow(phase, cmap="twilight", origin="lower")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_intensity_figure(values: np.ndarray, path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    im = ax.imshow(np.clip(values, 0.0, 1.0), cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_strip(frames: list[np.ndarray], padding: int = 4) -> np.ndarray:
    selected = [np.clip(frame, 0.0, 1.0) for frame in frames]
    spacer = np.ones((selected[0].shape[0], padding), dtype=np.float64) * 0.08
    strip = selected[0]
    for frame in selected[1:]:
        strip = np.concatenate([strip, spacer, frame], axis=1)
    return strip


def save_summary_figure(
    target: np.ndarray,
    hologram_phase: np.ndarray,
    clean_intensity: np.ndarray,
    clean_phase: np.ndarray,
    z_strip: np.ndarray,
    phase8_intensity: np.ndarray,
    path: str | Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    image_specs = [
        (target, "gray", "Target", 0.0, 1.0),
        (hologram_phase, "twilight", "Phase hologram", None, None),
        (clean_intensity, "gray", "Reconstruction", 0.0, 1.0),
        (clean_phase, "twilight", "Reconstructed phase", None, None),
        (z_strip, "gray", "Distance sweep", 0.0, 1.0),
    ]
    for ax, spec in zip(axes.flat[:5], image_specs):
        data, cmap, title, vmin, vmax = spec
        display = np.clip(data, 0.0, 1.0) if cmap == "gray" else data
        ax.imshow(display, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    profile_ax = axes.flat[5]
    center = target.shape[0] // 2
    x_axis = np.arange(target.shape[1])
    profile_ax.plot(x_axis, target[center], label="Target", linewidth=1.8)
    profile_ax.plot(
        x_axis,
        clean_intensity[center],
        label="Clean",
        linewidth=1.5,
    )
    profile_ax.plot(
        x_axis,
        phase8_intensity[center],
        label="Phase 8-bit",
        linewidth=1.2,
        linestyle="--",
    )
    profile_ax.set_title("Center profile")
    profile_ax.set_xlabel("Pixel index")
    profile_ax.set_ylabel("Normalized intensity")
    profile_ax.set_ylim(-0.02, 1.02)
    profile_ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_ablation_grid(
    images: list[tuple[str, np.ndarray]],
    path: str | Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (title, image) in zip(axes.flat, images):
        ax.imshow(np.clip(image, 0.0, 1.0), cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_error_heatmaps(
    heatmaps: list[tuple[str, np.ndarray]],
    path: str | Path,
) -> None:
    vmax = max(float(np.max(values)) for _, values in heatmaps)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9), constrained_layout=True)
    for ax, (title, values) in zip(axes.flat, heatmaps):
        im = ax.imshow(values, cmap="inferno", origin="lower", vmin=0.0, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02)
    cbar.set_label("Absolute error")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_metric_curves(
    noise_levels: list[int],
    noise_metrics: dict[str, list[float]],
    reference_lines: dict[str, dict[str, float]],
    path: str | Path,
) -> None:
    metric_names = ["psnr", "ssim", "nrmse"]
    titles = {
        "psnr": "PSNR",
        "ssim": "SSIM",
        "nrmse": "NRMSE",
    }
    ylabels = {"psnr": "PSNR (dB)", "ssim": "SSIM", "nrmse": "NRMSE"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    x = np.array(noise_levels, dtype=np.float64)
    reference_colors = {
        "Clean": "#4c78a8",
        "Phase 8-bit": "#f58518",
        "Mismatch": "#e45756",
        "Combined": "#54a24b",
    }

    for ax, metric_name in zip(axes, metric_names):
        ax.plot(
            x,
            noise_metrics[metric_name],
            marker="o",
            linewidth=1.8,
            color="#1f4e79",
            label="Poisson sweep",
        )
        for label, values in reference_lines.items():
            ax.axhline(
                values[metric_name],
                linestyle="--",
                linewidth=1.1,
                label=label,
                color=reference_colors.get(label, "#7f7f7f"),
            )
        ax.set_xscale("log", base=2)
        ax.set_title(titles[metric_name])
        ax.set_xlabel("Peak counts")
        ax.set_ylabel(ylabels[metric_name])
        ax.grid(alpha=0.25, linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_sweep_gif(
    frames: list[np.ndarray],
    gif_path: str | Path,
    duration_seconds: float,
) -> np.ndarray:
    gif_frames = []
    for frame in frames:
        unit = np.clip(frame, 0.0, 1.0)
        rgb = np.stack([unit, unit, unit], axis=-1)
        gif_frames.append((rgb * 255.0).astype(np.uint8))
    imageio.mimsave(gif_path, gif_frames, duration=duration_seconds)

    indices = np.linspace(0, len(frames) - 1, 5).astype(int)
    return build_strip([frames[idx] for idx in indices])
