#!/usr/bin/env python3
from typing import Any, Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

# -------------------------------
# Decision threshold
# -------------------------------
# Was hard-coded to 0.6 inside compute_metrics. It is a module-level constant
# now so that train_finetuning.py can set it once from --decision_threshold and
# every metric (the ones here and the ones added by enhanced_compute_metrics)
# uses the same cutoff. The default is unchanged, so nothing moves unless the
# flag is passed.
DECISION_THRESHOLD = 0.6


# -------------------------------
# Metrics
# -------------------------------
def compute_metrics(pred: Any) -> Dict[str, float]:
    """Compute accuracy, F1, MCC and ROC AUC of a Trainer prediction over the labelled residues."""
    logits = pred.predictions
    labels = pred.label_ids

    # Convert logits to probabilities using sigmoid
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > DECISION_THRESHOLD).astype(int)

    # Flatten arrays for masked evaluation
    labels_flat = labels.flatten()
    preds_flat = preds.flatten()
    probs_flat = probs.flatten()

    # Mask out ignored tokens (-100)
    mask = labels_flat != -100
    labels_masked = labels_flat[mask]
    preds_masked = preds_flat[mask]
    probs_masked = probs_flat[mask]

    # Compute metrics
    acc = accuracy_score(labels_masked, preds_masked)
    f1 = f1_score(labels_masked, preds_masked, zero_division=0)
    mcc = matthews_corrcoef(labels_masked, preds_masked)

    # Compute ROC AUC only if both classes are present
    try:
        auc = roc_auc_score(labels_masked, probs_masked)
    except ValueError:
        auc = float('nan')  # Undefined if only one class present

    return {"accuracy": acc, "f1": f1, "mcc": mcc, "roc_auc": auc}
