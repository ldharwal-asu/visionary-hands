"""
Evaluation Script — Visionary Hands Transformer Classifier
============================================================
Loads the trained model + scaler, runs inference on the test split,
and reports:
  • Top-1 and Top-5 accuracy
  • Per-class precision / recall / F1 (classification_report)
  • Confusion matrix heatmap (saved as PNG)

Usage:
    python -m src.evaluate \\
        --data_dir  data/processed \\
        --model_dir models \\
        --split     test

Outputs:
    confusion_matrix.png   — saved to current directory
    Printed metrics in terminal
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from sklearn.metrics import classification_report

from src.model import TransformerBlock
from src.train import load_split, load_scaler, apply_scaler


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def top_k_accuracy(y_true: np.ndarray, y_proba: np.ndarray, k: int = 5) -> float:
    """Compute top-k accuracy from probability matrix."""
    top_k = np.argsort(y_proba, axis=1)[:, -k:]
    correct = sum(y_true[i] in top_k[i] for i in range(len(y_true)))
    return correct / len(y_true)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    save_path: str = "confusion_matrix.png",
    max_classes: int = 40,
):
    """Save a confusion matrix heatmap.

    If there are more than max_classes classes, only the top-40 most
    frequent classes are shown to keep the plot readable.
    """
    from sklearn.metrics import confusion_matrix

    n = len(class_names)

    if n > max_classes:
        # Select the max_classes most frequent classes in y_true
        counts = np.bincount(y_true, minlength=n)
        top_idx = np.argsort(counts)[-max_classes:]
        mask = np.isin(y_true, top_idx)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        class_names = [class_names[i] for i in sorted(top_idx)]

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    fig_size = max(10, len(class_names) * 0.4)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    sns.heatmap(
        cm,
        annot=(len(class_names) <= 20),  # only show numbers for small grids
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.3,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0,  fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {save_path}")


# ──────────────────────────────────────────────
# Main evaluation function
# ──────────────────────────────────────────────

def evaluate(
    data_dir:  str = "data/processed",
    model_dir: str = "models",
    split:     str = "test",
):
    # ── Load data ──────────────────────────────
    print(f"Loading '{split}' split...")
    X, y_true = load_split(data_dir, split)
    print(f"  X{X.shape}, y{y_true.shape}")

    # ── Apply scaler ───────────────────────────
    scaler_path = os.path.join(model_dir, "scaler.npz")
    if os.path.isfile(scaler_path):
        scaler = load_scaler(scaler_path)
        X = apply_scaler(X, scaler)
        print("Scaler applied.")
    else:
        print(f"WARNING: scaler not found at {scaler_path} — using raw features.")

    # ── Load label map ─────────────────────────
    label_map_path = os.path.join(model_dir, "label_map.json")
    with open(label_map_path) as f:
        label_map = json.load(f)

    # label_map keys are strings ("0", "1", …)
    n_classes  = len(label_map)
    class_names = [label_map[str(i)] for i in range(n_classes)]

    # ── Load model ─────────────────────────────
    model_path = os.path.join(model_dir, "transformer_asl.h5")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"No trained model found at {model_path}. "
            "Run src/train.py first."
        )
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"TransformerBlock": TransformerBlock},
    )

    # ── Predict ────────────────────────────────
    print("Running inference...")
    y_proba = model.predict(X, batch_size=64, verbose=0)  # (N, n_classes)
    y_pred  = np.argmax(y_proba, axis=1)

    # ── Metrics ────────────────────────────────
    top1 = np.mean(y_pred == y_true)
    top5 = top_k_accuracy(y_true, y_proba, k=5)

    print("\n" + "=" * 60)
    print(f"  Top-1 Accuracy : {top1 * 100:.2f}%")
    print(f"  Top-5 Accuracy : {top5 * 100:.2f}%")
    print("=" * 60)

    print("\nPer-class report:")
    # Only show classes that appear in y_true
    present_names = [class_names[i] for i in sorted(set(y_true))]
    present_idxs  = sorted(set(y_true))
    print(classification_report(
        y_true, y_pred,
        labels=present_idxs,
        target_names=present_names,
        zero_division=0,
    ))

    # ── Confusion matrix ───────────────────────
    plot_confusion_matrix(y_true, y_pred, class_names)

    return top1, top5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the trained Visionary Hands model."
    )
    parser.add_argument("--data_dir",  default="data/processed")
    parser.add_argument("--model_dir", default="models")
    parser.add_argument(
        "--split", default="test",
        choices=["train", "val", "test"],
        help="Which data split to evaluate on (default: test)"
    )
    args = parser.parse_args()

    evaluate(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        split=args.split,
    )
