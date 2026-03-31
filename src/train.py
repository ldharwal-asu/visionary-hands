"""
Training Script — Visionary Hands Transformer Classifier
=========================================================
Loads preprocessed landmark arrays, fits a StandardScaler,
trains the Transformer model with callbacks, and saves the
best weights + scaler for inference.

Usage:
    python -m src.train \\
        --data_dir  data/processed \\
        --model_dir models \\
        --epochs    100 \\
        --batch_size 32

Outputs:
    models/transformer_asl.h5   — best model weights (highest val_accuracy)
    models/scaler.npz            — StandardScaler mean + scale (shape: 126,)
    training_history.png         — loss/accuracy curves

IMPORTANT: The scaler saved here MUST be loaded in app.py and evaluate.py.
           Without it, live predictions will be incorrect.
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)

from src.model import build_model, TransformerBlock  # noqa: F401


# ──────────────────────────────────────────────
# Data loading helpers
# ──────────────────────────────────────────────

def load_split(data_dir: str, split: str):
    """Load X.npy and y.npy for a given split.

    Returns (X, y) as float32 / int32 arrays.
    """
    x_path = os.path.join(data_dir, split, "X.npy")
    y_path = os.path.join(data_dir, split, "y.npy")

    if not os.path.isfile(x_path) or not os.path.isfile(y_path):
        raise FileNotFoundError(
            f"Missing split files for '{split}' in {data_dir}. "
            "Run src/preprocess.py first."
        )

    X = np.load(x_path).astype(np.float32)
    y = np.load(y_path).astype(np.int32)
    return X, y


# ──────────────────────────────────────────────
# Scaler helpers
# ──────────────────────────────────────────────

def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    """Fit a StandardScaler on training data.

    The scaler operates per-feature across the flattened (N*T, 126) array
    so that each of the 126 landmark coordinates is independently normalized.
    """
    n, t, f = X_train.shape
    X_flat = X_train.reshape(-1, f)
    scaler = StandardScaler()
    scaler.fit(X_flat)
    return scaler


def apply_scaler(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Apply a fitted scaler to an (N, T, F) array."""
    n, t, f = X.shape
    X_flat = X.reshape(-1, f)
    X_scaled = scaler.transform(X_flat).reshape(n, t, f)
    return X_scaled.astype(np.float32)


def save_scaler(scaler: StandardScaler, path: str):
    """Save scaler mean + scale to a .npz file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, mean=scaler.mean_, scale=scaler.scale_)
    print(f"Scaler saved → {path}")


def load_scaler(path: str) -> StandardScaler:
    """Reconstruct a StandardScaler from a saved .npz file."""
    data = np.load(path)
    scaler = StandardScaler()
    scaler.mean_ = data["mean"]
    scaler.scale_ = data["scale"]
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


# ──────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────

def plot_history(history, save_path: str = "training_history.png"):
    """Save a 2-panel loss/accuracy training curve plot."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="train loss")
    axes[0].plot(history.history["val_loss"], label="val loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train acc")
    axes[1].plot(history.history["val_accuracy"], label="val acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved → {save_path}")


# ──────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────

def train(
    data_dir: str = "data/processed",
    model_dir: str = "models",
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
):
    os.makedirs(model_dir, exist_ok=True)

    # ── Load data ──────────────────────────────
    print("Loading data...")
    X_train, y_train = load_split(data_dir, "train")
    X_val, y_val     = load_split(data_dir, "val")
    print(f"  Train: X{X_train.shape}, y{y_train.shape}")
    print(f"  Val:   X{X_val.shape},   y{y_val.shape}")

    # ── Fit & apply StandardScaler ──────────────
    print("Fitting StandardScaler on training data...")
    scaler  = fit_scaler(X_train)
    X_train = apply_scaler(X_train, scaler)
    X_val   = apply_scaler(X_val, scaler)
    save_scaler(scaler, os.path.join(model_dir, "scaler.npz"))

    # ── Infer n_classes from label_map ──────────
    label_map_path = os.path.join(model_dir, "label_map.json")
    with open(label_map_path) as f:
        label_map = json.load(f)
    n_classes = len(label_map)
    print(f"Number of classes: {n_classes}")

    # ── Build & compile model ───────────────────
    print("Building model...")
    model = build_model(n_classes=n_classes)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # ── Callbacks ──────────────────────────────
    model_path = os.path.join(model_dir, "transformer_asl.h5")
    callbacks = [
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1,
        ),
        TensorBoard(log_dir="logs/fit", histogram_freq=0),
    ]

    # ── Train ──────────────────────────────────
    print(f"\nTraining for up to {epochs} epochs (batch_size={batch_size})...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Save curves ────────────────────────────
    plot_history(history)

    best_val_acc = max(history.history["val_accuracy"])
    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Model saved → {model_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the Visionary Hands Transformer classifier."
    )
    parser.add_argument("--data_dir",   default="data/processed")
    parser.add_argument("--model_dir",  default="models")
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
