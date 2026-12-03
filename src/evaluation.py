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

def brier_and_ece(y_true, probs, n_bins=10):
    y_oh = np.eye(probs.shape[1])[y_true]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    conf, preds = probs.max(axis=1), probs.argmax(axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, b_conf, b_acc = 0.0, [], []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i else (conf >= bins[i]) & (conf <= bins[i + 1])
        if m.any():
            cm, am = float(conf[m].mean()), float(acc[m].mean())
            ece += (m.sum() / len(y_true)) * abs(am - cm)
            b_conf.append(cm); b_acc.append(am)
    return brier, float(ece), b_conf, b_acc