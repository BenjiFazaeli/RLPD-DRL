"""Classification metrics for the failure predictor."""

import numpy as np


def classification_metrics(
    probs: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    """Computes threshold-free classification quality metrics.

    Args:
        probs: Float array of shape [M] with predicted probabilities for
            the valid rows.
        labels: Float array of shape [M] with binary labels for the same
            rows.

    Returns:
        AUROC, AUPRC, Brier score, and base rate keyed as pred_auroc,
        pred_auprc, pred_brier, and pred_base_rate; metrics undefined for
        a single-class batch are reported as NaN.
    """
    raise NotImplementedError
