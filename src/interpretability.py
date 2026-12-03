import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.model_selection import train_test_split

from data_loader import SEED, load_kmnist


def save_heatmap_28x28(matrix_28x28, title, colorbar_label, out_path, cmap="inferno"):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(matrix_28x28, cmap=cmap, interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(colorbar_label, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Coluna (pixel)")
    ax.set_ylabel("Linha (pixel)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_sec5_interpretability():
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)

    _, _, X_test, y_test = load_kmnist()
    lgbm = joblib.load("outputs/models/gradient_boosting.joblib")
    logreg = joblib.load("outputs/models/logreg.joblib")

    # 1a. MDI real por ganho de impureza (LightGBM)
    mdi_vec = lgbm.booster_.feature_importance(importance_type="gain").astype(float)
    mdi_norm = mdi_vec / mdi_vec.sum()
    save_heatmap_28x28(
        mdi_norm.reshape(28, 28),
        "Importância MDI (Gain) — LightGBM",
        "Importância Relativa",
        "outputs/figures/mapa_mdi.pdf",
    )

    # 1b. MDA via permutação em subamostra estratificada de 2.000 imagens do teste
    _, X_sub, _, y_sub = train_test_split(
        X_test, y_test, test_size=2000, stratify=y_test, random_state=SEED
    )
    perm = permutation_importance(
        lgbm, X_sub, y_sub, n_repeats=5, scoring="accuracy", random_state=SEED, n_jobs=-1
    )
    mda_vec = perm.importances_mean
    save_heatmap_28x28(
        mda_vec.reshape(28, 28),
        "Importância MDA (Permutação) — LightGBM",
        "Queda Média na Acurácia",
        "outputs/figures/mapa_mda.pdf",
    )

    # 2. Contraste com |beta| médio da Regressão Logística (reconstruído via VarianceThreshold)
    mean_abs_beta = np.abs(logreg.named_steps["clf"].coef_).mean(axis=0, keepdims=True)
    beta_28x28 = logreg.named_steps["var"].inverse_transform(mean_abs_beta).reshape(28, 28)
    save_heatmap_28x28(
        beta_28x28,
        "Magnitude Média |β| — Regressão Logística",
        "Média |β| nas 10 classes",
        "outputs/figures/mapa_betas_linear.pdf",
        cmap="viridis",
    )

    # 3. Gráficos de Dependência Parcial (PDP) para os top-2 pixels do MDA na classe 2 (su)
    target_class = 2
    top2_mda = [int(i) for i in np.argsort(mda_vec)[::-1][:2]]
    top2_mdi = [int(i) for i in np.argsort(mdi_norm)[::-1][:2]]
    coords_mda = [[idx // 28, idx % 28] for idx in top2_mda]
    coords_mdi = [[idx // 28, idx % 28] for idx in top2_mdi]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    PartialDependenceDisplay.from_estimator(
        lgbm,
        X_sub[:1000],
        features=top2_mda,
        target=target_class,
        ax=axes,
        random_state=SEED,
    )
    for ax, (r, c) in zip(axes, coords_mda):
        ax.set_xlabel(f"Intensidade do pixel ({r}, {c})")
        ax.set_ylabel(f"Dependência Parcial (Classe {target_class} — su)")
        ax.grid(True, linestyle="--", alpha=0.5)
    fig.suptitle("Dependência Parcial (PDP) — Top-2 Pixels segundo o MDA", fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/figures/pdp_top2_pixels.pdf", bbox_inches="tight")
    plt.close(fig)

    interp_summary = {
        "mda_sample_size": 2000,
        "mda_n_repeats": 5,
        "pdp_target_class": target_class,
        "top2_mda": [
            {"feature_idx": idx, "row": idx // 28, "col": idx % 28, "mda_mean": round(float(mda_vec[idx]), 6)}
            for idx in top2_mda
        ],
        "top2_mdi": [
            {"feature_idx": idx, "row": idx // 28, "col": idx % 28, "mdi_rel": round(float(mdi_norm[idx]), 6)}
            for idx in top2_mdi
        ],
    }
    with open("outputs/metrics/sec5_interpretability.json", "w", encoding="utf-8") as f:
        json.dump(interp_summary, f, indent=2, ensure_ascii=False)

    print("✔ Interpretabilidade salva em outputs/metrics/sec5_interpretability.json e outputs/figures/")


if __name__ == "__main__":
    run_sec5_interpretability()