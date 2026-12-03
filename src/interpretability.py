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


def run_sec5_interpretability():
    lgbm = joblib.load("outputs/models/gradient_boosting.joblib")

    # 1a. MDI real por ganho de impureza
    mdi = lgbm.booster_.feature_importance(importance_type="gain").astype(float)
    mdi = (mdi / mdi.sum()).reshape(28, 28)
    # Salvar heatmap em "outputs/figures/mapa_mdi.pdf"

    # 1b. MDA com subamostra estratificada de 2.000 amostras do teste (rápido e estável)
    _, X_sub, _, y_sub = train_test_split(X_test, y_test, test_size=2000, stratify=y_test, random_state=SEED)
    perm = permutation_importance(lgbm, X_sub, y_sub, n_repeats=5, random_state=SEED, n_jobs=-1)
    mda_vec = perm.importances_mean
    mda = mda_vec.reshape(28, 28)
    # Salvar heatmap em "outputs/figures/mapa_mda.pdf"
    

    logreg = joblib.load("outputs/models/logreg.joblib")
    mean_abs_beta = np.abs(logreg.named_steps["clf"].coef_).mean(axis=0, keepdims=True)
    beta_28x28 = logreg.named_steps["var"].inverse_transform(mean_abs_beta).reshape(28, 28)
    # Salvar heatmap em "outputs/figures/mapa_betas_linear.pdf"



if __name__ == "__main__":
    run_sec5_interpretability()