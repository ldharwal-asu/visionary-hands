"""
Transformer-based ASL Sign Classifier
======================================
Architecture:
  Input(SEQ_LEN, FEAT_DIM)
    → Dense(d_model)               # linear projection
    → + PositionalEncoding         # sine-cosine temporal encoding
    → TransformerBlock × num_blocks
    → GlobalAveragePooling1D
    → Dense(64, relu) → Dropout(0.3)
    → Dense(n_classes, softmax)

Usage:
    from src.model import build_model, TransformerBlock
    model = build_model(n_classes=100)
    model.summary()
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LayerNormalization,
    MultiHeadAttention, GlobalAveragePooling1D
)


def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """Standard Vaswani et al. sine-cosine positional encoding.

    Returns array of shape (seq_len, d_model).
    """
    positions = np.arange(seq_len)[:, np.newaxis]          # (T, 1)
    dims = np.arange(d_model)[np.newaxis, :]               # (1, D)
    angle_rates = 1.0 / np.power(10000.0, (2 * (dims // 2)) / d_model)
    angles = positions * angle_rates                        # (T, D)

    pe = np.zeros_like(angles)
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe.astype(np.float32)                            # (T, D)


class TransformerBlock(tf.keras.layers.Layer):
    """Single transformer encoder block.

    Pre-norm variant: LayerNorm → sub-layer → residual.
    """

    def __init__(self, d_model: int = 128, num_heads: int = 4,
                 ffn_dim: int = 256, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.dropout_rate = dropout

        self.attention = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout
        )
        self.ffn_dense1 = Dense(ffn_dim, activation="relu")
        self.ffn_dense2 = Dense(d_model)

        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

    def call(self, x, training: bool = False):
        # Multi-head self-attention + residual
        attn_out = self.attention(x, x, training=training)
        attn_out = self.dropout1(attn_out, training=training)
        out1 = self.layernorm1(x + attn_out)

        # Feed-forward network + residual
        ffn_out = self.ffn_dense1(out1)
        ffn_out = self.ffn_dense2(ffn_out)
        ffn_out = self.dropout2(ffn_out, training=training)
        return self.layernorm2(out1 + ffn_out)

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "dropout": self.dropout_rate,
        })
        return config


def build_model(
    n_classes: int,
    seq_len: int = 30,
    feat_dim: int = 126,
    d_model: int = 128,
    num_heads: int = 4,
    num_blocks: int = 2,
    ffn_dim: int = 256,
    dropout: float = 0.1,
) -> tf.keras.Model:
    """Build and return the Transformer ASL classifier.

    Args:
        n_classes:  Number of ASL sign classes.
        seq_len:    Number of frames per sequence (default 30).
        feat_dim:   Feature dimension per frame (default 126 = 21 landmarks
                    × 2 hands × 3 coords).
        d_model:    Internal embedding dimension.
        num_heads:  Number of attention heads.
        num_blocks: Number of stacked TransformerBlock layers.
        ffn_dim:    Feed-forward hidden dimension inside each block.
        dropout:    Dropout rate for attention and feed-forward layers.

    Returns:
        Compiled-ready tf.keras.Model.
    """
    inputs = Input(shape=(seq_len, feat_dim), name="landmark_input")

    # Linear projection to d_model
    x = Dense(d_model, name="input_projection")(inputs)

    # Add fixed positional encoding (broadcast over batch)
    pe = positional_encoding(seq_len, d_model)              # (T, d_model)
    x = x + tf.cast(pe, tf.float32)

    # Stack transformer encoder blocks
    for i in range(num_blocks):
        x = TransformerBlock(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            name=f"transformer_block_{i}"
        )(x)

    # Temporal aggregation
    x = GlobalAveragePooling1D(name="global_avg_pool")(x)

    # Classification head
    x = Dense(64, activation="relu", name="classifier_dense")(x)
    x = Dropout(0.3, name="classifier_dropout")(x)
    outputs = Dense(n_classes, activation="softmax", name="predictions")(x)

    return Model(inputs=inputs, outputs=outputs, name="visionary_hands_transformer")


if __name__ == "__main__":
    model = build_model(n_classes=100)
    model.summary()
