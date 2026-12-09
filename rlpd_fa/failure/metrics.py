"""Classification metrics for the failure predictor."""

import numpy as np
from sklearn import metrics as sk_metrics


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
        an empty or single-class batch are reported as NaN.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    out = {
        "pred_auroc": float("nan"),
        "pred_auprc": float("nan"),
        "pred_brier": float("nan"),
        "pred_base_rate": float("nan"),
    }
    if len(labels) == 0:
        return out
    out["pred_base_rate"] = float(labels.mean())
    out["pred_brier"] = float(((probs - labels) ** 2).mean())
    if len(np.unique(labels)) < 2:
        return out
    out["pred_auroc"] = float(sk_metrics.roc_auc_score(labels, probs))
    out["pred_auprc"] = float(sk_metrics.average_precision_score(labels, probs))
    return out
