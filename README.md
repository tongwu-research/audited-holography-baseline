# Phase-Only Holography Baseline

Numerical baseline for phase-only holography. The repository generates a synthetic target, solves a phase-only hologram with Gerchberg-Saxton (GS), propagates the field with a padded finite-window angular-spectrum operator, and measures relative degradation under count-space Poisson noise, 8-bit phase quantization, and axial distance mismatch.

This repository should be read as a numerical baseline. It is not a calibrated optical model, not a full BL-ASM reference implementation, and not an experimental benchmark.

## Reproduction

Use one Python interpreter consistently from environment creation through testing and execution. The pinned requirements need Python `>=3.11`; `numpy==2.3.5` does not install on Python `3.10`.

```bash
python3.13 -m venv .venv  # or another Python >=3.11 interpreter
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/run_main_pipeline.py --config configs/main.yaml
python -m pytest -q tests
```

`configs/main.yaml` records the exposed numerical settings for the default run, including the spectral guard toggle, pad factor, Poisson count levels, and the combined-condition count level. `results/run_metadata.json` records the effective settings, package versions, Python version, and runtime for the committed sample run.

## Outputs

The default run writes figures, CSV tables, raw arrays, and metadata to `results/`. Main files:

- `fig_summary_main.png`
- `fig_ablation_grid.png`
- `fig_metric_curves.png`
- `fig_error_heatmaps.png`
- `propagation_sweep.gif`
- `metrics_vs_noise.csv`
- `ablation_metrics.csv`
- `summary_table.csv`
- `raw_arrays.npz`
- `run_metadata.json`

## Interpretation

On the committed default run, 8-bit phase quantization is effectively neutral relative to the clean baseline under the primary fixed-scale metrics, while `+5%` axial mismatch is the dominant degradation. The clean baseline itself is only a moderate match to the synthetic target (`PSNR 12.12 dB`, `SSIM 0.665`), so the conclusions are relative within this operator rather than claims of high absolute fidelity.

## Limits

- The target is synthetic and mildly smoothed.
- The propagation operator uses zero padding, central cropping, and an on-axis spectral guard as an alias-suppression approximation.
- Poisson noise is sampled in count space using the clean reconstructed peak as the detector full-scale reference.
- The study does not model aberrations, SLM deadspace, phase nonlinearity, read noise, dark current, or sensor nonlinearity.

For the short summary, see `PROJECT_OVERVIEW.md`. For the technical note and final audit record, see `report/technical_report.md` and `report/final_audit_report.md`.
