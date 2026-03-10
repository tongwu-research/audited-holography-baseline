# Technical Note

For setup and reproduction, see `README.md`. For the short repository summary, see `PROJECT_OVERVIEW.md`.

## Pipeline

This repository implements a monochromatic phase-only holography baseline. A synthetic target is generated offline, a phase map is synthesized with Gerchberg-Saxton (GS), and the image-plane field is evaluated with an angular-spectrum transfer function. The default run uses the settings in `configs/main.yaml`; `results/run_metadata.json` records the Python environment and the effective pipeline settings for the committed sample outputs.

Figure `fig_summary_main.png` shows the target, the phase hologram, the clean reconstruction, the reconstructed phase, a distance sweep strip, and a center profile.

![Summary](../results/fig_summary_main.png)

## Model

The default setup uses scalar free-space propagation at `532 nm` on a `512 x 512` grid with `8 um` sampling and a nominal propagation distance of `0.50 m`. The source-plane constraint is unit amplitude with free phase.

The mathematical core is a same-sampling ASM kernel. The end-to-end pipeline uses zero padding, propagation on the padded grid, central cropping, and an on-axis rectangular spectral guard. That makes the deployed operator a finite-window numerical approximation with alias suppression, not a full generalized BL-ASM reference implementation.

The target is synthetic: Siemens star, concentric rings, corner stripe blocks, and a weak central cross. It is mildly Gaussian-smoothed (`sigma = 0.9` pixels), so it should be read as a controlled numerical probe rather than a realistic optical scene.

## Stress Conditions

Poisson noise is injected on image-plane intensity in detector-count space, using the clean reconstructed peak as the detector full-scale reference:

`counts ~ Poisson(I_raw * peak_counts / I_clean_peak)`

`I_noisy = counts * I_clean_peak / peak_counts`

This is still a simplified detector model. It does not include read noise, dark current, nonlinearity, or quantum-efficiency effects.

The main quantization study is 8-bit phase quantization on the wrapped hologram phase over `[0, 2pi)`. Axial mismatch is modeled as a `+5%` propagation-distance error at reconstruction time without hologram re-optimization. The combined condition stacks phase 8-bit, axial mismatch, and Poisson sampling at `256` peak counts. It is a stress combination inside the same numerical operator, not a calibrated full-system physical scenario.

## Evaluation

The primary metrics use a fixed clean-reference scale so gain errors remain visible. The main tables report PSNR, SSIM, NRMSE, and MSE under that convention. CSV outputs also include Pearson correlation, cosine similarity, and a windowed energy ratio. Display-normalized metrics are still saved, but only as secondary diagnostics because they can hide gain error and can slightly reorder near-tied cases.

## Results

Figure `fig_ablation_grid.png` compares the target, clean reconstruction, Poisson noise at `256` peak counts, 8-bit phase quantization, axial mismatch, and the combined stress case.

![Ablation grid](../results/fig_ablation_grid.png)

Figure `fig_metric_curves.png` plots fixed-scale PSNR, SSIM, and NRMSE across the Poisson count sweep.

![Metric curves](../results/fig_metric_curves.png)

Figure `fig_error_heatmaps.png` shows absolute error for the main degraded conditions under a common display scale.

![Error heatmaps](../results/fig_error_heatmaps.png)

`propagation_sweep.gif` shows the reconstruction around focus.

![Propagation sweep](../results/propagation_sweep.gif)

The current default run produced the following primary fixed-scale metrics:

| Condition | PSNR (dB) | SSIM | NRMSE | MSE |
| --- | ---: | ---: | ---: | ---: |
| Clean | 12.120 | 0.665 | 0.248 | 0.06138 |
| Poisson (256 peak counts) | 12.104 | 0.655 | 0.248 | 0.06161 |
| Phase 8-bit | 12.120 | 0.665 | 0.248 | 0.06138 |
| Axial mismatch (+5%) | 10.429 | 0.506 | 0.301 | 0.09060 |
| Combined | 10.416 | 0.500 | 0.301 | 0.09087 |
| Sensor intensity 8-bit | 12.120 | 0.666 | 0.248 | 0.06138 |

The main relative conclusion remains stable: 8-bit phase quantization is effectively neutral under the primary metrics, while `+5%` axial mismatch is the dominant degradation. The combined case is only slightly worse than mismatch alone.

The clean case should not be oversold. Its absolute agreement with the target is only moderate (`PSNR 12.12 dB`, `SSIM 0.665`), so the repository supports relative in-simulation comparison more than strong claims of high-fidelity reconstruction.

## Limitations

- The target is synthetic and mildly smoothed.
- Only one wavelength, one grid, and one propagation geometry are included.
- GS is a baseline alternating-projection solver, not a global inverse method.
- The spectral guard is an alias-suppression approximation, not a literature-complete BL-ASM implementation.
- The padded and cropped pipeline operator is not an exactly invertible same-window propagator.
- The study does not include aberrations, SLM deadspace, phase nonlinearity, realistic camera electronics, or experimental calibration.
- Dependencies are pinned, but the repository does not vendor a full offline environment.

## Audit Position

This repository is an audited numerical baseline with explicit caveats. It is suitable for controlled relative comparisons inside its own operator. It is not a basis for strong claims about hardware performance or full physical realism.
