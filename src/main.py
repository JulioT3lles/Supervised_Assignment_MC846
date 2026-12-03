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

    models_ready = Path("outputs/models/cnn.joblib").exists() and Path("outputs/models/cnn.joblib").stat().st_size > 1000
    if not args.skip_train or not models_ready:
        run_sec4_pipeline()
    run_sec5_evaluation()
    run_sec5_interpretability()

if __name__ == "__main__":
    main()