# Final Audit Report

## Executive Summary

This audit inspected the full repository, reran the default pipeline, and reran the test suite from the documented execution path. The core numerical story is now technically modest and mostly aligned with the implementation: the repository presents a synthetic phase-only GS baseline using a padded finite-window ASM operator, not a physically calibrated holography benchmark.

The main issues found were reproducibility and presentation issues rather than fresh numerical failures. Before the audit fixes, the public documentation mixed interpreters (`python3` for the pipeline, bare `pytest` for tests), did not state the Python version requirement implied by the pinned dependencies, and left several numerically relevant settings as hard-coded constants rather than exposed run settings. Those points are now explicit in config, metadata, and the README.

After the fixes, the repository is suitable for external sharing as a numerical baseline with visible caveats. It should still not be presented as strong evidence of physical fidelity or experimental realism.

## Scientific Validity Assessment

### Propagation model

The current documentation is now consistent with the implementation. The deployed operator is a padded finite-window ASM approximation with central cropping and an on-axis spectral guard. It is no longer described as if it were a full BL-ASM reference implementation.

The same-window, unguarded ASM path remains internally consistent, as reflected by the propagation sanity tests. The guarded padded/cropped path is intentionally more limited and is now described that way.

### GS solver

The solver remains a standard alternating-projection baseline:

- source-plane constraint: unit amplitude, free phase
- image-plane constraint: target amplitude `sqrt(target_intensity)`

`results/gs_history.csv` logs the pre-projection image-plane amplitude residual, a display-oriented MSE, and the fitted amplitude scale. That matches the current implementation and is a defensible description of what the history means.

### Metrics and conclusions

The primary metrics remain fixed-scale. That is the correct choice here because independent display normalization can hide gain error and can make near-tied conditions appear misleadingly equal or even reversed.

The current saved outputs support the main relative conclusion:

- phase 8-bit remains effectively identical to the clean baseline under the primary metrics
- axial mismatch remains the dominant degradation
- the combined case is only slightly worse than mismatch alone

The audit also keeps the important limitation visible: the clean reconstruction is only a moderate match to the target (`PSNR 12.12 dB`, `SSIM 0.665`). The repository should therefore be read as a relative comparison inside one operator, not as a high-fidelity reconstruction result.

### Noise, mismatch, and quantization

The Poisson model is now described consistently as count-space based, referenced to the clean reconstructed peak. That is scientifically safer than calling it a photon-faithful detector model.

Phase quantization is described consistently with the implementation: uniform 8-bit bins on wrapped phase over `[0, 2pi)`, without duplicating the upper endpoint.

The combined condition remains coherent as a stacked numerical stress case: phase quantization, axial mismatch, and count-space Poisson sampling are applied in sequence without re-optimizing the hologram. The wording now makes clear that this is a stress combination inside the simulated operator, not a full physical system claim.

## Numerical Correctness Assessment

The audit reran `python -m pytest -q tests` and obtained `12 passed`. The tests cover:

- propagation round-trip and energy consistency in the same-window unguarded regime
- plane-wave and distance-sensitivity sanity checks
- phase quantizer endpoint handling
- metric sensitivity to gain error
- GS improvement over random initialization
- determinism
- config validation for the ablation Poisson count

The default pipeline was rerun successfully with:

```bash
python scripts/run_main_pipeline.py --config configs/main.yaml
```

The regenerated tables remain numerically consistent with the documented conclusions. In particular:

- `phase_8bit` is marginally worse than `clean` on the primary metrics, not better
- `axial_mismatch_5pct` is substantially worse than `clean`
- `combined` is slightly worse than `axial_mismatch_5pct`

No new numerical inconsistency was found in the current implementation after the audit fixes.

## Reproducibility Assessment

This was the weakest part of the repository before the final audit and required direct fixes.

### What was wrong

- The README mixed interpreters: `python3` for the pipeline and bare `pytest` for tests.
- The pinned dependencies implicitly required Python `>=3.11`, but the README did not say so.
- `requirements.txt` did not include `pytest`, even though the README told users to run the tests.
- Several numerically relevant settings were hard-coded in the pipeline instead of being exposed through config or recorded in metadata.

### What is fixed now

- The README now requires one Python interpreter throughout and states the Python `>=3.11` constraint.
- The documented test command is now `python -m pytest -q tests`.
- `pytest==8.3.4` was added to `requirements.txt`.
- `configs/main.yaml` now exposes the Poisson count sweep, the ablation Poisson count, the combined-condition count, the sensor-intensity quantization level, the spectral-guard toggle, and the pad factor.
- `results/run_metadata.json` now records effective pipeline settings in addition to the YAML config.

Residual limitation: the repository still relies on an online package install and does not vendor a full offline environment snapshot.

## External-Facing Repository Assessment

The external presentation is clearer and more consistent.

- `README.md` is shorter, technically tighter, and no longer contains a stale machine-specific runtime claim.
- `PROJECT_OVERVIEW.md` now describes the current audited state directly instead of narrating earlier fixes.
- `report/technical_report.md` now states the operator limits, the moderate clean-case quality, and the meaning of the combined condition more plainly.
- Count-space noise is labeled as counts rather than photons.
- The dead `save_gif()` helper was removed.
- Redundant interim audit and cleanup documents were removed so the repository reads like a final package instead of an iterative workspace dump.

The repository now reads as a final package rather than an intermediate working directory, while keeping the scientific limitations visible.

## Issues Fixed

- Exposed hidden numerical settings in `configs/main.yaml`
- Added config validation for inconsistent Poisson-ablation settings
- Added effective pipeline settings to `results/run_metadata.json`
- Standardized public reproduction commands on one interpreter
- Added the missing `pytest` dependency
- Rewrote external-facing documentation to weaken overstated or stale wording
- Replaced "peak photons" wording with "peak counts"
- Removed redundant internal audit/cleanup artifacts
- Removed one dead utility function

## Remaining Limitations

- The target is synthetic and mildly smoothed.
- The clean reconstruction quality is only moderate.
- The propagation operator is a finite-window approximation with an alias-suppression guard.
- Only one wavelength, grid, and propagation geometry are included.
- The detector and SLM models remain simplified.
- The repository is reproducible from pinned packages, but not from a fully vendorized offline environment.

## Final Trust Level For External Sharing

Ready with minor caveats.

Those caveats are scientific scope caveats, not hidden defects: this is an audited in-simulation baseline, not an experimentally calibrated or fully physically realistic holography package.

## Final Top-Level Tree

```text
.
├── .gitignore
├── PROJECT_OVERVIEW.md
├── README.md
├── configs/
├── report/
├── requirements.txt
├── results/
├── scripts/
├── src/
└── tests/
```
