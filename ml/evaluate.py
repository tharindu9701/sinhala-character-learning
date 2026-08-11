"""Evaluate the k-NN baseline and the CNN on the exact same held-out test
images, and write a side-by-side comparison. See docs/ml-task.md.

Usage: python ml/evaluate.py
"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed", "dataset.npz")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
# Index order matches CATEGORY_DICT in preprocess.py / docs/ml-task.md
CLASS_NAMES = ["a (අ)", "ae (ඇ)", "e (එ)", "u (උ)"]
# matplotlib's default font (DejaVu Sans) has no Sinhala glyphs, so plots
# use the romanized names only; text/JSON output keeps the full labels.
PLOT_LABELS = ["a", "ae", "e", "u"]


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(PLOT_LABELS)))
    ax.set_yticks(range(len(PLOT_LABELS)))
    ax.set_xticklabels(PLOT_LABELS, rotation=45, ha="right")
    ax.set_yticklabels(PLOT_LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate_knn(data):
    model = joblib.load(os.path.join(REPO_ROOT, "models", "knn_baseline.sav"))
    X_test, y_test = data["knn_test"], data["y_test"]
    return y_test, model.predict(X_test)


def evaluate_cnn(data):
    model = tf.keras.models.load_model(os.path.join(REPO_ROOT, "models", "cnn.keras"))
    X_test, y_test = data["cnn_test"], data["y_test"]
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    return y_test, y_pred


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data = np.load(DATA_PATH)

    summary = {}
    for name, fn in [("knn_baseline", evaluate_knn), ("cnn", evaluate_cnn)]:
        y_true, y_pred = fn(data)
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
        cm = confusion_matrix(y_true, y_pred)
        plot_confusion(cm, f"{name} confusion matrix", os.path.join(RESULTS_DIR, f"{name}_confusion.png"))
        summary[name] = {"accuracy": acc, "report": report}
        print(f"\n{name}: accuracy={acc:.4f}")
        print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    out_path = os.path.join(RESULTS_DIR, "comparison.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved comparison to {out_path}")


if __name__ == "__main__":
    main()
