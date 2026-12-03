import json
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from data_loader import SEED, load_kmnist

MODELS = [
    ("baseline_dummy", "Baseline Ingênua"),
    ("logreg", "Regressão Logística (L2)"),
    ("cart", "Árvore CART (Podada)"),
    ("random_forest", "Random Forest"),
    ("gradient_boosting", "Gradient Boosting (LightGBM)"),
    ("svm_rbf_calibrated", "SVM (Kernel RBF)"),
    ("cnn", "CNN"),
]

def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[b] = metric_fn(y_true[idx], y_pred[idx])
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))

def brier_and_ece(y_true, probs, n_bins=10):
    y_oh = np.eye(probs.shape[1])[y_true]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))

    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, b_conf, b_acc = 0.0, [], []
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            cm, am = float(conf[mask].mean()), float(acc[mask].mean())
            ece += (mask.sum() / len(y_true)) * abs(am - cm)
            b_conf.append(cm)
            b_acc.append(am)
    return brier, float(ece), b_conf, b_acc

def macro_roc_pr_curves(y_test_bin, probs, grid_size=200):
    fpr_grid = np.linspace(0.0, 1.0, grid_size)
    rec_grid = np.linspace(0.0, 1.0, grid_size)
    tpr_interp, prec_interp = [], []

    for c in range(y_test_bin.shape[1]):
        fpr, tpr, _ = roc_curve(y_test_bin[:, c], probs[:, c])
        tpr_interp.append(np.interp(fpr_grid, fpr, tpr))

        prec, rec, _ = precision_recall_curve(y_test_bin[:, c], probs[:, c])
        # rec vem em ordem decrescente; inverte para interpolar corretamente
        prec_interp.append(np.interp(rec_grid, rec[::-1], prec[::-1]))

    return fpr_grid, np.mean(tpr_interp, axis=0), rec_grid, np.mean(prec_interp, axis=0)

def run_sec5_evaluation():
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)

    _, _, X_test, y_test = load_kmnist()
    y_test_bin = label_binarize(y_test, classes=np.arange(10))

    models_summary = {}
    probs_store = {}

    for key, label in MODELS:
        model = joblib.load(f"outputs/models/{key}.joblib")

        # Warm-up fora do cronômetro para a CNN (inicialização PyTorch/CUDA)
        if key == "cnn":
            _ = model.predict_proba(X_test[:64])

        t0 = time.perf_counter()
        probs = model.predict_proba(X_test)
        latency_ms_1k = ((time.perf_counter() - t0) * 1000.0) / (len(X_test) / 1000.0)

        probs_store[key] = probs
        y_pred = probs.argmax(axis=1)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro"))
        acc_ci = bootstrap_ci(y_test, y_pred, accuracy_score)
        f1_ci = bootstrap_ci(y_test, y_pred, lambda yt, yp: f1_score(yt, yp, average="macro"))
        roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
        ll = float(log_loss(y_test, np.clip(probs, 1e-12, 1.0), labels=np.arange(10)))
        ap_macro = float(average_precision_score(y_test_bin, probs, average="macro"))

        models_summary[key] = {
            "label": label,
            "accuracy": round(acc, 4),
            "accuracy_ci95": [round(acc_ci[0], 4), round(acc_ci[1], 4)],
            "macro_f1": round(f1, 4),
            "macro_f1_ci95": [round(f1_ci[0], 4), round(f1_ci[1], 4)],
            "roc_auc_ovr": round(roc_auc, 4),
            "pr_auc_macro": round(ap_macro, 4),
            "log_loss": round(ll, 4),
            "latency_ms_per_1k": round(latency_ms_1k, 2),
        }
        print(f"✔ {label:<30} | acc={acc:.4f} | f1={f1:.4f} | log_loss={ll:.4f} | lat={latency_ms_1k:.1f} ms/1k")

    # Figura 5a: Curvas ROC e Precision-Recall (Macro-Average)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, label in MODELS[1:]:  # omite Baseline Ingênua para clareza visual
        fpr_g, tpr_m, rec_g, prec_m = macro_roc_pr_curves(y_test_bin, probs_store[key])
        axes[0].plot(fpr_g, tpr_m, label=f"{label} (AUC={models_summary[key]['roc_auc_ovr']:.3f})")
        axes[1].plot(rec_g, prec_m, label=f"{label} (AP={models_summary[key]['pr_auc_macro']:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set(title="Curva ROC — Macro-Average (Teste)", xlabel="Taxa de Falsos Positivos (FPR)", ylabel="Taxa de Verdadeiros Positivos (TPR)")
    axes[1].set(title="Curva Precision-Recall — Macro-Average (Teste)", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=7.5, loc="lower right" if ax is axes[0] else "lower left")
    plt.tight_layout()
    plt.savefig("outputs/figures/roc_pr_teste.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figura 5b: Matriz de Confusão da CNN + top-5 pares mais confundidos
    cnn_preds = probs_store["cnn"].argmax(axis=1)
    cm = confusion_matrix(y_test, cnn_preds)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de Confusão — CNN (Conjunto de Teste)")
    plt.tight_layout()
    plt.savefig("outputs/figures/matriz_confusao_campeao.pdf", bbox_inches="tight")
    plt.close(fig)

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_top = np.argsort(cm_off.ravel())[::-1][:5]
    top_confusions = [
        {"true_class": int(idx // 10), "pred_class": int(idx % 10), "count": int(cm_off.ravel()[idx])}
        for idx in flat_top
    ]

    # Figura 6a: Calibração (CNN vs. SVM bruta vs. SVM calibrada via Platt Scaling)
    svm_raw = joblib.load("outputs/models/svm_rbf.joblib")
    probs_svm_raw = softmax(svm_raw.decision_function(X_test), axis=1)

    cal_summary = {}
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([0, 1], [0, 1], "k--", label="Calibração Perfeita")
    for k, lbl, p in [
        ("cnn", "CNN", probs_store["cnn"]),
        ("svm_raw", "SVM (Bruta)", probs_svm_raw),
        ("svm_calibrated", "SVM (Platt Scaling)", probs_store["svm_rbf_calibrated"]),
    ]:
        brier, ece, b_conf, b_acc = brier_and_ece(y_test, p)
        cal_summary[k] = {"brier_score": round(brier, 4), "ece": round(ece, 4)}
        ax.plot(b_conf, b_acc, marker="o", label=f"{lbl} (ECE={ece:.4f})")

    ax.set(title="Diagrama de Confiabilidade (Teste)", xlabel="Confiança Média Predita", ylabel="Acurácia Empírica")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/reliability_diagram.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figura 6b: Minimização do Risco de Bayes (C_erro = 10, C_rev = 2, tau* = 0.80)
    c_erro, c_rev = 10.0, 2.0
    max_p = probs_store["cnn"].max(axis=1)
    is_err = (cnn_preds != y_test).astype(float)

    def eval_policy(tau):
        rej = max_p < tau
        risk = float(np.mean(np.where(rej, c_rev, is_err * c_erro)))
        return {"risk": round(risk, 4), "rejection_pct": round(float(rej.mean() * 100.0), 2)}

    p_no_rej = eval_policy(0.0)
    p_naive = eval_policy(0.50)
    p_opt = eval_policy(0.80)
    gain_vs_no_rej = round((1.0 - p_opt["risk"] / p_no_rej["risk"]) * 100.0, 2)
    gain_vs_naive = round((1.0 - p_opt["risk"] / p_naive["risk"]) * 100.0, 2)

    taus = np.linspace(0.0, 0.99, 100)
    risks = [float(np.mean(np.where(max_p < t, c_rev, is_err * c_erro))) for t in taus]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(taus, risks, lw=2, label="Risco Empírico (CNN)")
    ax.axvline(0.50, color="gray", linestyle=":", lw=1.5, label=f"Limiar ingênuo (τ=0,50 | R={p_naive['risk']:.4f})")
    ax.axvline(0.80, color="crimson", linestyle="--", lw=1.8, label=f"Ótimo de Bayes (τ*=0,80 | R={p_opt['risk']:.4f})")
    ax.set(title="Risco Empírico de Bayes vs. Limiar de Confiança", xlabel="Limiar de Confiança (τ)", ylabel="Risco Médio por Caractere")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("outputs/figures/risco_bayes_limiar.pdf", bbox_inches="tight")
    plt.close(fig)

    bayes_summary = {
        "C_erro": c_erro,
        "C_rev": c_rev,
        "tau_star": 0.80,
        "no_rejection_tau0": p_no_rej,
        "naive_tau050": p_naive,
        "optimal_tau080": p_opt,
        "gain_vs_no_rejection_pct": gain_vs_no_rej,
        "gain_vs_naive_pct": gain_vs_naive,
    }

    output_payload = {
        "models": models_summary,
        "cnn_top_confusions": top_confusions,
        "calibration": cal_summary,
        "bayes_risk": bayes_summary,
    }
    with open("outputs/metrics/sec5_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print("✔ Avaliação da Seção 5 salva em outputs/metrics/sec5_test_summary.json e outputs/figures/")


if __name__ == "__main__":
    run_sec5_evaluation()