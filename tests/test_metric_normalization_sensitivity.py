from __future__ import annotations

import numpy as np

from holo_trial.metrics import compute_metrics, mse


def test_metrics_do_not_treat_gain_error_as_perfect_match() -> None:
    reference = np.array(
        [
            [0.0, 0.2, 0.6],
            [0.1, 0.5, 1.0],
            [0.05, 0.25, 0.8],
        ],
        dtype=np.float64,
    )
    estimate = 0.4 * reference

    assert mse(reference, estimate) > 0.0
    metrics = compute_metrics(reference, estimate)
    assert metrics["ssim"] < 0.999
    assert metrics["display_ssim"] > metrics["ssim"]
    assert metrics["display_mse"] < metrics["mse"]
