"""Train the k-NN baseline on the shared, reproducible split from
preprocess.py, so it's directly comparable to train_cnn.py on the exact
same test images. See docs/ml-task.md.

Usage: python ml/train_knn.py
"""
import os

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed", "dataset.npz")
MODEL_OUT = os.path.join(REPO_ROOT, "models", "knn_baseline.sav")


def main():
    data = np.load(DATA_PATH)
    X_train, X_test = data["knn_train"], data["knn_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"k-NN baseline test accuracy: {acc:.4f}")

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"Saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
