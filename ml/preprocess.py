"""Load the labeled dataset, build k-NN (8x8 flat) and CNN (32x32) feature
arrays from the *same* source images, and produce one shared, reproducible
train/test split so the two models in docs/ml-task.md are directly
comparable - not just both "80/20 splits" but the same physical images
in each split.

Usage:
    python ml/preprocess.py

Writes ml/data/processed/dataset.npz
"""
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed")

# Canonical class order - must match docs/ml-task.md
CATEGORY_DICT = {"a": 0, "ae": 1, "e": 2, "u": 3}
KNN_SIZE = 8
CNN_SIZE = 32
RANDOM_STATE = 42
TEST_SIZE = 0.2


def preprocess_for_cnn(img):
    """Resize, Otsu-binarize, normalize to [0, 1].

    Otsu removes pen-pressure/background shading noise so the k-NN vs CNN
    comparison is about resolution and model capacity, not about which
    model handles noisy grayscale better.
    """
    img = cv2.resize(img, (CNN_SIZE, CNN_SIZE))
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (img.astype(np.float32) / 255.0)[..., np.newaxis]


def load_dataset():
    knn_images, cnn_images, labels = [], [], []
    for category, label in sorted(CATEGORY_DICT.items(), key=lambda kv: kv[1]):
        class_dir = os.path.join(DATASET_DIR, category)
        for fname in sorted(os.listdir(class_dir)):
            path = os.path.join(class_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            knn_images.append(cv2.resize(img, (KNN_SIZE, KNN_SIZE)))
            cnn_images.append(preprocess_for_cnn(img))
            labels.append(label)
    return (
        np.array(knn_images, dtype=np.uint8),
        np.array(cnn_images, dtype=np.float32),
        np.array(labels, dtype=np.int64),
    )


def main():
    knn_data, cnn_data, target = load_dataset()
    print(f"Loaded {len(target)} images across {len(CATEGORY_DICT)} classes")

    indices = np.arange(len(target))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=target
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "dataset.npz")
    np.savez(
        out_path,
        knn_train=knn_data[train_idx].reshape(len(train_idx), -1),
        knn_test=knn_data[test_idx].reshape(len(test_idx), -1),
        cnn_train=cnn_data[train_idx],
        cnn_test=cnn_data[test_idx],
        y_train=target[train_idx],
        y_test=target[test_idx],
    )
    print(f"Train: {len(train_idx)}  Test: {len(test_idx)}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
