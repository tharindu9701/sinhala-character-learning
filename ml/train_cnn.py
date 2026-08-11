"""Train a small CNN on the shared, reproducible split from preprocess.py,
with light on-the-fly augmentation since the dataset is small (~270 images
across 4 classes). No flips: mirroring a handwritten letter changes which
glyph it looks like, so only rotation/shift/zoom are used. See
docs/ml-task.md.

Usage: python ml/train_cnn.py
"""
import os

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed", "dataset.npz")
MODEL_OUT = os.path.join(REPO_ROOT, "models", "cnn.keras")
NUM_CLASSES = 4
RANDOM_STATE = 42
BATCH_SIZE = 16


def build_model():
    return models.Sequential([
        layers.Input(shape=(32, 32, 1)),
        layers.Conv2D(16, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])


def make_augmenter():
    # Kept outside the saved model: augmentation only makes sense during
    # training, and some of these layers aren't worth carrying into the
    # TensorFlow.js export.
    return tf.keras.Sequential([
        layers.RandomRotation(0.04),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomZoom(0.08),
    ])


def main():
    data = np.load(DATA_PATH)
    X_train, X_test = data["cnn_train"], data["cnn_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=RANDOM_STATE, stratify=y_train
    )

    augmenter = make_augmenter()
    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
        .shuffle(len(X_tr), seed=RANDOM_STATE)
        .batch(BATCH_SIZE)
        .map(lambda x, y: (augmenter(x, training=True), y))
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE)

    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=15, restore_best_weights=True
    )
    model.fit(train_ds, validation_data=val_ds, epochs=150, callbacks=[early_stop], verbose=2)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"CNN test accuracy: {test_acc:.4f}")

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    model.save(MODEL_OUT)
    print(f"Saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
