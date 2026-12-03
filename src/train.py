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
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from data_loader import SEED, get_kfold, get_validation_split, load_kmnist
from models import CNNClassifier, build_base_estimators

OUTPUT_DIRS = ["outputs/figures", "outputs/models", "outputs/metrics"]


def ensure_output_dirs() -> None:
    for folder in OUTPUT_DIRS:
        Path(folder).mkdir(parents=True, exist_ok=True)


def plot_cart_validation_curve(X_tr, y_tr, X_val, y_val):
    ensure_output_dirs()
    t0 = time.perf_counter()

    depths = [4, 8, 12, 16, 20, 28, None]
    depth_labels = [str(d) if d is not None else "None" for d in depths]
    tr_d, val_d = [], []

    alphas = [0.0, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3]
    alpha_labels = [f"{a:.0e}" if a > 0 else "0" for a in alphas]
    tr_a, val_a = [], []

    pbar = tqdm(total=len(depths) + len(alphas), desc="[1/6] Curvas CART (depth & ccp_alpha)")
    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=SEED)
        clf.fit(X_tr, y_tr)
        tr_d.append(accuracy_score(y_tr, clf.predict(X_tr)))
        val_d.append(accuracy_score(y_val, clf.predict(X_val)))
        pbar.update(1)

    for a in alphas:
        clf = DecisionTreeClassifier(max_depth=None, ccp_alpha=a, random_state=SEED)
        clf.fit(X_tr, y_tr)
        tr_a.append(accuracy_score(y_tr, clf.predict(X_tr)))
        val_a.append(accuracy_score(y_val, clf.predict(X_val)))
        pbar.update(1)
    pbar.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(depth_labels, tr_d, marker="o", label="Treino")
    axes[0].plot(depth_labels, val_d, marker="s", label="Validação")
    axes[0].set_title("Validação CART — Profundidade Máxima")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("Acurácia")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(alpha_labels, tr_a, marker="o", label="Treino")
    axes[1].plot(alpha_labels, val_a, marker="s", label="Validação")
    axes[1].set_title("Validação CART — Poda Custo-Complexidade")
    axes[1].set_xlabel("ccp_alpha (α)")
    axes[1].set_ylabel("Acurácia")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("outputs/figures/curva_validacao_cart.pdf", bbox_inches="tight")
    plt.close(fig)
    tqdm.write(f"✔ Curvas CART concluídas em {time.perf_counter() - t0:.1f}s")


def plot_cnn_learning_curve(history: dict):
    ensure_output_dirs()
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train_loss"], marker="o", label="Perda Treino")
    ax.plot(epochs, history["val_loss"], marker="s", label="Perda Validação")
    ax.set_title("Curva de Aprendizado — CNN (Entropia Cruzada)")
    ax.set_xlabel("Época")
    ax.set_ylabel("Log-Loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/curva_aprendizado_cnn.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_ensemble_sensitivity(X_tr, y_tr, X_val, y_val):
    ensure_output_dirs()

    # 1. Número de árvores M
    t0 = time.perf_counter()
    ms = [10, 30, 60, 100, 150, 200]
    rf_m, gb_m = [], []
    pbar_m = tqdm(ms, desc="[2/6] Sensibilidade M (RF e LightGBM)")
    for m in pbar_m:
        pbar_m.set_postfix_str(f"M={m} (RF)")
        rf = RandomForestClassifier(
            n_estimators=m, max_features="sqrt", n_jobs=-1, random_state=SEED
        )
        rf.fit(X_tr, y_tr)
        rf_m.append(accuracy_score(y_val, rf.predict(X_val)))

        pbar_m.set_postfix_str(f"M={m} (LGBM)")
        gb = LGBMClassifier(
            n_estimators=m,
            learning_rate=0.1,
            max_depth=8,
            num_leaves=63,
            verbose=-1,
            n_jobs=-1,
            random_state=SEED,
        )
        gb.fit(X_tr, y_tr)
        gb_m.append(accuracy_score(y_val, gb.predict(X_val)))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(ms, rf_m, marker="o", label="Random Forest")
    ax.plot(ms, gb_m, marker="s", label="Gradient Boosting (LightGBM)")
    ax.set_title("Sensibilidade ao Número de Árvores (M)")
    ax.set_xlabel("M (estimadores / iterações)")
    ax.set_ylabel("Acurácia (Validação)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/sensibilidade_M.pdf", bbox_inches="tight")
    plt.close(fig)
    tqdm.write(f"✔ Sensibilidade M concluída em {time.perf_counter() - t0:.1f}s")

    # 2. Profundidade máxima
    t0 = time.perf_counter()
    depths = [3, 6, 10, 15, 25]
    rf_d, gb_d = [], []
    pbar_d = tqdm(depths, desc="[3/6] Sensibilidade depth (RF e LightGBM)")
    for d in pbar_d:
        pbar_d.set_postfix_str(f"depth={d} (RF)")
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=d, max_features="sqrt", n_jobs=-1, random_state=SEED
        )
        rf.fit(X_tr, y_tr)
        rf_d.append(accuracy_score(y_val, rf.predict(X_val)))

        pbar_d.set_postfix_str(f"depth={d} (LGBM)")
        gb = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=d,
            num_leaves=min(2**d - 1, 127),
            verbose=-1,
            n_jobs=-1,
            random_state=SEED,
        )
        gb.fit(X_tr, y_tr)
        gb_d.append(accuracy_score(y_val, gb.predict(X_val)))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(depths, rf_d, marker="o", label="Random Forest")
    ax.plot(depths, gb_d, marker="s", label="Gradient Boosting (LightGBM)")
    ax.set_title("Sensibilidade à Profundidade Máxima")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Acurácia (Validação)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/sensibilidade_depth.pdf", bbox_inches="tight")
    plt.close(fig)
    tqdm.write(f"✔ Sensibilidade depth concluída em {time.perf_counter() - t0:.1f}s")

    # 3. Taxa de aprendizado (Boosting)
    t0 = time.perf_counter()
    lrs = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]
    gb_lr = []
    pbar_lr = tqdm(lrs, desc="[4/6] Sensibilidade lr (LightGBM)")
    for lr in pbar_lr:
        pbar_lr.set_postfix_str(f"lr={lr}")
        gb = LGBMClassifier(
            n_estimators=120,
            learning_rate=lr,
            max_depth=8,
            num_leaves=63,
            verbose=-1,
            n_jobs=-1,
            random_state=SEED,
        )
        gb.fit(X_tr, y_tr)
        gb_lr.append(accuracy_score(y_val, gb.predict(X_val)))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(lrs, gb_lr, marker="s", color="#d95f02")
    ax.set_title("Sensibilidade à Taxa de Aprendizado (Boosting)")
    ax.set_xlabel("Taxa de Aprendizado (η)")
    ax.set_ylabel("Acurácia (Validação)")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/figures/sensibilidade_lr.pdf", bbox_inches="tight")
    plt.close(fig)
    tqdm.write(f"✔ Sensibilidade lr concluída em {time.perf_counter() - t0:.1f}s")


def tune_hyperparameters(X_tr, y_tr, X_val, y_val):
    """
    Executa Grid Search (5-fold CV para modelos leves; holdout 50k/10k para SVM)
    e Random Search (5-fold CV para RF; holdout 50k/10k para LightGBM e CNN).
    """
    t0 = time.perf_counter()
    base = build_base_estimators()
    kf = get_kfold(5)
    best_params = {}
    tuned_models = {
        "baseline_dummy": base["baseline_dummy"],
        "cart_unpruned": base["cart_unpruned"],
    }

    # PredefinedSplit 50k treino (-1) / 10k validação (0) sem refit redundante
    X_comb = np.vstack([X_tr, X_val])
    y_comb = np.concatenate([y_tr, y_val])
    test_fold = np.concatenate([np.full(len(y_tr), -1), np.zeros(len(y_val), dtype=int)])
    ps = PredefinedSplit(test_fold)

    steps = ["logreg", "cart", "random_forest", "svm_rbf", "gradient_boosting", "cnn"]
    pbar = tqdm(steps, desc="[5/6] Otimização de Hiperparâmetros")

    for step in pbar:
        pbar.set_postfix_str(step)

        if step == "logreg":
            gs = GridSearchCV(
                base["logreg"],
                param_grid={"clf__C": [0.01, 0.1, 1.0]},
                cv=kf,
                scoring="accuracy",
                n_jobs=-1,
            )
            gs.fit(X_tr, y_tr)
            best_params["logreg"] = {
                "strategy": "GridSearchCV (5-Fold Estratificado)",
                "params": gs.best_params_,
                "cv_acc": round(float(gs.best_score_), 4),
            }
            tuned_models["logreg"] = clone(base["logreg"]).set_params(**gs.best_params_)

        elif step == "cart":
            gs = GridSearchCV(
                base["cart"],
                param_grid={
                    "max_depth": [12, 16, 20, None],
                    "ccp_alpha": [0.0, 1e-4, 5e-4],
                },
                cv=kf,
                scoring="accuracy",
                n_jobs=-1,
            )
            gs.fit(X_tr, y_tr)
            best_params["cart"] = {
                "strategy": "GridSearchCV (5-Fold Estratificado)",
                "params": gs.best_params_,
                "cv_acc": round(float(gs.best_score_), 4),
            }
            tuned_models["cart"] = clone(base["cart"]).set_params(**gs.best_params_)

        elif step == "random_forest":
            rs = RandomizedSearchCV(
                base["random_forest"],
                param_distributions={
                    "n_estimators": [100, 150],
                    "max_depth": [20, 30, None],
                    "max_features": ["sqrt", 0.05],
                },
                n_iter=4,
                cv=kf,
                scoring="accuracy",
                random_state=SEED,
                n_jobs=-1,
            )
            rs.fit(X_tr, y_tr)
            best_params["random_forest"] = {
                "strategy": "RandomizedSearchCV (5-Fold Estratificado)",
                "params": rs.best_params_,
                "cv_acc": round(float(rs.best_score_), 4),
            }
            tuned_models["random_forest"] = clone(base["random_forest"]).set_params(
                **rs.best_params_
            )

        elif step == "svm_rbf":
            gs = GridSearchCV(
                base["svm_rbf"],
                param_grid={"clf__C": [1.0, 5.0], "clf__gamma": ["scale", 0.001]},
                cv=ps,
                scoring="accuracy",
                refit=False,
                n_jobs=-1,
            )
            gs.fit(X_comb, y_comb)
            best_params["svm_rbf"] = {
                "strategy": "GridSearchCV (Holdout Estratificado 50k/10k)",
                "params": gs.best_params_,
                "val_acc": round(float(gs.best_score_), 4),
            }
            tuned_models["svm_rbf"] = clone(base["svm_rbf"]).set_params(**gs.best_params_)

        elif step == "gradient_boosting":
            rs = RandomizedSearchCV(
                base["gradient_boosting"],
                param_distributions={
                    "n_estimators": [100, 150],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [6, 10],
                    "num_leaves": [31, 63],
                },
                n_iter=4,
                cv=ps,
                scoring="accuracy",
                refit=False,
                random_state=SEED,
                n_jobs=1,  # LGBM já usa n_jobs=-1 internamente
            )
            rs.fit(X_comb, y_comb)
            best_params["gradient_boosting"] = {
                "strategy": "RandomizedSearchCV (Holdout Estratificado 50k/10k)",
                "params": rs.best_params_,
                "val_acc": round(float(rs.best_score_), 4),
            }
            tuned_models["gradient_boosting"] = clone(base["gradient_boosting"]).set_params(
                **rs.best_params_
            )

        elif step == "cnn":
            candidates = [
                {"lr": 1e-3, "dropout": 0.25, "weight_decay": 1e-4},
                {"lr": 5e-4, "dropout": 0.20, "weight_decay": 1e-4},
                {"lr": 1e-3, "dropout": 0.35, "weight_decay": 5e-4},
            ]
            best_acc, best_cfg = -1.0, candidates[0]
            for cfg in candidates:
                cand_cnn = CNNClassifier(epochs=8, seed=SEED, **cfg)
                cand_cnn.fit(X_tr, y_tr)
                acc = float(accuracy_score(y_val, cand_cnn.predict(X_val)))
                if acc > best_acc:
                    best_acc, best_cfg = acc, cfg

            best_params["cnn"] = {
                "strategy": "Random Search (Holdout Estratificado 50k/10k, 8 épocas)",
                "params": {**best_cfg, "epochs": 12},
                "val_acc_8ep": round(best_acc, 4),
            }
            tuned_models["cnn"] = CNNClassifier(epochs=12, seed=SEED, **best_cfg)

    with open("outputs/metrics/best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, ensure_ascii=False)

    tqdm.write(f"✔ Hiperparâmetros otimizados em {time.perf_counter() - t0:.1f}s")
    return tuned_models, best_params


def fit_calibrated_svm(svm_50k, X_val, y_val):
    """Calibra a SVM via Platt Scaling (sigmoid) estritamente sobre X_val (sem data leakage)."""
    try:
        from sklearn.frozen import FrozenEstimator

        cal_svm = CalibratedClassifierCV(FrozenEstimator(svm_50k), method="sigmoid")
    except ImportError:
        cal_svm = CalibratedClassifierCV(svm_50k, method="sigmoid", cv="prefit")

    cal_svm.fit(X_val, y_val)
    return cal_svm


def run_sec4_pipeline():
    ensure_output_dirs()
    t_start = time.perf_counter()

    X_train, y_train, _, _ = load_kmnist()
    X_tr, X_val, y_tr, y_val = get_validation_split(X_train, y_train, val_size=10000)

    # 1. Curvas diagnósticas
    plot_cart_validation_curve(X_tr, y_tr, X_val, y_val)
    plot_ensemble_sensitivity(X_tr, y_tr, X_val, y_val)

    # 2. Busca de hiperparâmetros (5-Fold CV + Holdout 50k/10k)
    models, best_params = tune_hyperparameters(X_tr, y_tr, X_val, y_val)
    summary = {}

    # 3. Avaliação na validação (50k/10k) e retreino final (60k)
    pbar_models = tqdm(models.items(), desc="[6/6] Treino Final & Persistência")
    for name, model in pbar_models:
        t_mod = time.perf_counter()

        pbar_models.set_postfix_str(f"{name}: fit 50k")
        if name == "cnn":
            model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
            plot_cnn_learning_curve(model.history_)
        else:
            model.fit(X_tr, y_tr)

        pbar_models.set_postfix_str(f"{name}: avaliando val/treino")
        val_preds = model.predict(X_val)
        tr_preds = model.predict(X_tr)

        # Salva versão calibrada da SVM usando o modelo ajustado nos 50k + validação de 10k
        if name == "svm_rbf":
            pbar_models.set_postfix_str("svm_rbf: calibrando Platt Scaling em X_val")
            cal_svm = fit_calibrated_svm(clone(model).fit(X_tr, y_tr), X_val, y_val)
            joblib.dump(cal_svm, "outputs/models/svm_rbf_calibrated.joblib")

        # Retreino final nos 60.000 exemplos medindo tempo total de ajuste
        pbar_models.set_postfix_str(f"{name}: retreino 60k")
        final_model = clone(model)
        t0 = time.perf_counter()
        final_model.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        joblib.dump(final_model, f"outputs/models/{name}.joblib")

        val_acc = float(accuracy_score(y_val, val_preds))
        summary[name] = {
            "best_params": best_params.get(name, {}).get("params", "default"),
            "train_acc_50k": round(float(accuracy_score(y_tr, tr_preds)), 4),
            "val_acc_10k": round(val_acc, 4),
            "val_macro_f1_10k": round(float(f1_score(y_val, val_preds, average="macro")), 4),
            "full_train_time_s": round(float(train_time_s), 2),
        }
        tqdm.write(
            f"✔ {name:<18} | val_acc={val_acc:.4f} | treino_60k={train_time_s:.1f}s | etapa={time.perf_counter() - t_mod:.1f}s"
        )

    with open("outputs/metrics/sec4_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"\nConcluído em {(time.perf_counter() - t_start) / 60:.1f} min! "
        "Resultados em outputs/metrics/sec4_summary.json e outputs/metrics/best_params.json"
    )


if __name__ == "__main__":
    run_sec4_pipeline()