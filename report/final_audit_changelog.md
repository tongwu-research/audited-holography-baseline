# Final Audit Changelog

## Documentation

- `README.md`
  - Rewrote setup instructions around a single Python interpreter and an explicit Python `>=3.11` requirement.
  - Removed the stale machine-specific runtime claim.
  - Added the moderate clean-case quality caveat and sharper operator limits.
- `PROJECT_OVERVIEW.md`
  - Replaced change-history language with a direct summary of the current audited state.
- `report/technical_report.md`
  - Rewrote the report around count-space Poisson wording, finite-window propagation honesty, the combined-condition interpretation, and the moderate clean-case caveat.
- `report/final_audit_plan.md`
  - Added the final audit scope, early risks, and planned checks.
- `report/final_audit_report.md`
  - Added the final audit findings and readiness verdict.

## Code And Config

- `configs/main.yaml`
  - Exposed Poisson count settings, combined-condition count, sensor-intensity quantization level, spectral-guard toggle, and pad factor.
- `src/holo_trial/config.py`
  - Renamed Poisson settings from photons to counts and added config validation.
- `src/holo_trial/pipeline.py`
  - Replaced hard-coded numerical settings with config-driven values.
  - Renamed CSV labeling from photons to counts.
  - Added effective pipeline settings to metadata.
- `src/holo_trial/utils.py`
  - Removed the unused `save_gif()` helper.
  - Added `pytest` to recorded package versions.
- `src/holo_trial/visualization.py`
  - Relabeled the Poisson sweep x-axis from photons to counts.
- `requirements.txt`
  - Added an explicit Python-version note and the missing `pytest` dependency.

## Tests

- `tests/test_determinism.py`
  - Updated config construction for the expanded schema.
- `tests/test_config_validation.py`
  - Added a validation test for inconsistent Poisson-ablation settings.

## Removed Files

- `report/audit_report_strict.md`
- `report/audit_changelog.md`
- `report/repo_cleanup_plan.md`
- `repo_cleanup_summary.md`
