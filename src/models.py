import numpy as np
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset


class SimpleKMNISTCNN(nn.Module):
    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CNNClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper compatível com scikit-learn que recebe X no formato (N, 784) e serializa em CPU."""

    def __init__(
        self,
        lr: float = 1e-3,
        dropout: float = 0.25,
        weight_decay: float = 1e-4,
        epochs: int = 12,
        batch_size: int = 128,
        seed: int = 42,
    ):
        self.lr = lr
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.classes_ = np.unique(y)
        self.model_ = SimpleKMNISTCNN(dropout=self.dropout).to(device)

        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.CrossEntropyLoss()

        X_tensor = torch.tensor(X.reshape(-1, 1, 28, 28), dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)

        g = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(X_tensor, y_tensor),
            batch_size=self.batch_size,
            shuffle=True,
            generator=g,
        )

        self.history_ = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for _ in range(self.epochs):
            self.model_.to(device).train()  
            total_loss, correct, total = 0.0, 0, 0
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = self.model_(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(by)
                correct += (logits.argmax(dim=1) == by).sum().item()
                total += len(by)

            self.history_["train_loss"].append(total_loss / total)
            self.history_["train_acc"].append(correct / total)

            if X_val is not None and y_val is not None:
                val_probs = self.predict_proba(X_val)
                val_preds = val_probs.argmax(axis=1)
                eps = 1e-12
                v_loss = -np.mean(
                    np.log(np.clip(val_probs[np.arange(len(y_val)), y_val], eps, 1.0))
                )
                self.history_["val_loss"].append(float(v_loss))
                self.history_["val_acc"].append(float(np.mean(val_preds == y_val)))

        # Garante serialização portátil independente de GPU
        self.model_.cpu()
        return self

    def predict_proba(self, X):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_.to(device).eval()

        X_tensor = torch.tensor(X.reshape(-1, 1, 28, 28), dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_tensor), batch_size=512, shuffle=False)
        probs = []
        with torch.no_grad():
            for (bx,) in loader:
                bx = bx.to(device)
                logits = self.model_(bx)
                probs.append(torch.softmax(logits, dim=1).cpu().numpy())

        return np.vstack(probs)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_base_estimators():
    """Retorna estimadores base antes da sintonia de hiperparâmetros."""
    return {
        "baseline_dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": Pipeline([
            ("var", VarianceThreshold(0.0)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "cart_unpruned": DecisionTreeClassifier(
            max_depth=None, ccp_alpha=0.0, random_state=42
        ),
        "cart": DecisionTreeClassifier(random_state=42),
        "svm_rbf": Pipeline([
            ("var", VarianceThreshold(0.0)),
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=False, random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(
            max_features="sqrt", n_jobs=-1, random_state=42
        ),
        "gradient_boosting": LGBMClassifier(
            objective="multiclass",
            num_class=10,
            verbose=-1,
            n_jobs=-1,
            random_state=42,
        ),
        "cnn": CNNClassifier(epochs=12, seed=42),
    }