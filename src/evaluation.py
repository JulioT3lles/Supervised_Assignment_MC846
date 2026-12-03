import json, sys, time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib, matplotlib.pyplot as plt, numpy as np
from scipy.special import softmax
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    confusion_matrix, f1_score, log_loss, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize
from data_loader import SEED, load_kmnist

def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    scores = [metric_fn(y_true[idx], y_pred[idx])
              for idx in (rng.integers(0, len(y_true), size=len(y_true)) for _ in range(n_boot))]
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))

