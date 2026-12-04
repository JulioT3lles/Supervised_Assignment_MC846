import argparse, sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation import run_sec5_evaluation
from interpretability import run_sec5_interpretability
from train import run_sec4_pipeline

def main():
    parser = argparse.ArgumentParser(description="Pipeline completo KMNIST (MC846)")
    parser.add_argument("--skip-train", action="store_true", help="Usa modelos salvos em outputs/models/")
    args = parser.parse_args()

    required = [
        "baseline_dummy", "logreg", "cart", "random_forest",
        "gradient_boosting", "svm_rbf", "svm_rbf_calibrated", "cnn",
    ]
    def is_real_model(path: Path) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        with path.open("rb") as f:
            return not f.read(40).startswith(b"version https://git-lfs")

    models_ready = all(is_real_model(Path(f"outputs/models/{m}.joblib")) for m in required)
    
    if not args.skip_train or not models_ready:
        run_sec4_pipeline()
    run_sec5_evaluation()
    run_sec5_interpretability()


if __name__ == "__main__":
    main()