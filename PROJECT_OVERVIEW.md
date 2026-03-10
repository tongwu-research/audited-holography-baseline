# Project Overview

This repository packages a compact offline baseline for phase-only holography. The default pipeline uses a synthetic target, a phase-only GS solver, and a padded finite-window angular-spectrum propagator with central cropping and an on-axis spectral guard. Robustness is evaluated under count-space Poisson sampling, 8-bit phase quantization, and `+5%` axial mismatch.

The primary metrics use a fixed reference scale so gain errors remain visible. Display-normalized metrics are still saved, but only as secondary diagnostics. The phase quantizer uses uniform bins over `[0, 2pi)` without duplicating the upper endpoint, and `gs_history.csv` records the pre-projection image-plane amplitude residual rather than only a display-oriented error.

Main result: phase 8-bit is nearly identical to the clean baseline under the primary metrics, while axial mismatch is the main failure mode.

Main caution: the clean case is only a moderate match to the target, and the operator is still a finite-window numerical approximation. The repository is suitable for audited in-simulation comparison, not for strong physical-fidelity claims.
