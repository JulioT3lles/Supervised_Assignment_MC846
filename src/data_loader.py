import os
import random
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torchvision import datasets

SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_kmnist(root: str = "./data"):
    set_global_seed(SEED)
    train_ds = datasets.KMNIST(root=root, train=True, download=True)
    test_ds = datasets.KMNIST(root=root, train=False, download=True)

    X_train = train_ds.data.view(len(train_ds), -1).float().numpy() / 255.0
    y_train = train_ds.targets.numpy()

    X_test = test_ds.data.view(len(test_ds), -1).float().numpy() / 255.0
    y_test = test_ds.targets.numpy()

    return X_train, y_train, X_test, y_test


def get_validation_split(X_train, y_train, val_size: int = 10000):
    """Retorna (X_tr, X_val, y_tr, y_val) estratificados."""
    return train_test_split(
        X_train,
        y_train,
        test_size=val_size,
        stratify=y_train,
        random_state=SEED,
    )


def get_kfold(n_splits: int = 5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)