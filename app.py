"""
Visionary Hands — Real-Time ASL Translation Application
=========================================================
Opens the webcam, detects hand landmarks with MediaPipe Holistic,
runs the trained Transformer classifier every 30 frames (~1 second),
and uses a local Ollama LLM to build grammatical English sentences.

Controls:
    Q / ESC   — quit
    C         — clear the current word list and sentence
    S         — force-send current words to Ollama right now

Requirements:
    • Trained model:   models/transformer_asl.h5
    • Scaler:          models/scaler.npz
    • Label map:       models/label_map.json
    • Ollama running:  ollama serve  (optional — graceful fallback)

Usage:
    python app.py [--model_dir models] [--camera 0]
"""

import os
import sys
import json
import argparse
import threading
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from src.model import TransformerBlock
from src.train import load_scaler, apply_scaler
from src.preprocess import (
    _landmarks_to_array,
    smooth_sequence,
    resize_sequence,
    SEQ_LEN,
)
from src.ollama_client import signs_to_sentence, check_ollama_available

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
PREDICT_EVERY  = 30      # Run classifier every N frames (~1 s @ 30 FPS)
CONF_THRESHOLD = 0.60    # Minimum softmax confidence to accept a prediction
SENTENCE_EVERY = 10      # Send to Ollama after accumulating this many words
MAX_WORDS_SHOW = 5       # How many recent words to show on screen

# UI colours (BGR)
COLOR_GREEN  = (0,  220,  80)
COLOR_ORANGE = (0,  165, 255)
COLOR_WHITE  = (255, 255, 255)
COLOR_PANEL  = (0,    0,   0)

# ──────────────────────────────────────────────
# Load artefacts
# ──────────────────────────────────────────────

def load_artefacts(model_dir: str):
    """Load model, scaler, and label map. Exit on missing files."""
    model_path      = os.path.join(model_dir, "transformer_asl.h5")
    scaler_path     = os.path.join(model_dir, "scaler.npz")
    label_map_path  = os.path.join(model_dir, "label_map.json")

    missing = [p for p in (model_path, scaler_path, label_map_path)
               if not os.path.isfile(p)]
    if missing:
        print("ERROR: Missing required files:")
        for p in missing:
            print(f"  {p}")
        print("\nRun the following commands first:")
        print("  python -m src.preprocess ...")
        print("  python -m src.train ...")
        sys.exit(1)

    print("Loading model...")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"TransformerBlock": TransformerBlock},
    )

    scaler = load_scaler(scaler_path)

    with open(label_map_path) as f:
        label_map = json.load(f)   # keys are strings: "0", "1", …

    return model, scaler, label_map


# ──────────────────────────────────────────────
# Prediction helper
# ──────────────────────────────────────────────

def predict_sign(
    frame_buffer: deque,
    model,
    scaler,
    label_map: dict,
) -> tuple[str, float] | tuple[None, float]:
    """Run the classifier on the rolling frame buffer.

    Returns (label, confidence) or (None, 0.0) if below threshold.
    """
    if len(frame_buffer) < SEQ_LEN:
        return None, 0.0

    seq = np.stack(frame_buffer, axis=0).astype(np.float32)  # (30, 126)
    seq = smooth_sequence(seq)
    seq = resize_sequence(seq, target_len=SEQ_LEN)

    # Scale: reshape to (30, 126), apply per-feature scaler, reshape back
    n, f = seq.shape
    seq_scaled = scaler.transform(seq).reshape(1, n, f)        # (1, 30, 126)

    proba = model.predict(seq_scaled, verbose=0)[0]            # (n_classes,)
    top_idx = int(np.argmax(proba))
    confidence = float(proba[top_idx])

    if confidence < CONF_THRESHOLD:
        return None, confidence

    label = label_map.get(str(top_idx), f"SIGN_{top_idx}")
    return label, confidence


# ──────────────────────────────────────────────
# UI drawing helpers
# ──────────────────────────────────────────────

def draw_panel(frame: np.ndarray, words: list, sentence: str) -> np.ndarray:
    """Draw a semi-transparent bottom panel with words and sentence."""
    h, w = frame.shape[:2]
    panel_h = 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Recent words (green)
    recent = words[-MAX_WORDS_SHOW:]
    words_text = "  ".join(recent) if recent else "—"
    cv2.putText(
        frame, f"Words: {words_text}",
        (12, h - panel_h + 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GREEN, 2, cv2.LINE_AA,
    )

    # Sentence (orange)
    sentence_display = sentence if sentence else "..."
    cv2.putText(
        frame, f"Sentence: {sentence_display}",
        (12, h - panel_h + 72),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_ORANGE, 2, cv2.LINE_AA,
    )

    # Footer hint
    cv2.putText(
        frame, "Q=Quit  C=Clear  S=Send now",
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_WHITE, 1, cv2.LINE_AA,
    )
    return frame


def draw_confidence(frame: np.ndarray, label: str | None, conf: float):
    """Draw the latest predicted word and confidence in the top-left."""
    if label is None:
        return
    text = f"{label}  ({conf * 100:.0f}%)"
    cv2.putText(
        frame, text, (12, 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_GREEN, 2, cv2.LINE_AA,
    )


# ──────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────

def run(model_dir: str = "models", camera_idx: int = 0):
    model, scaler, label_map = load_artefacts(model_dir)

    # Check Ollama
    ollama_ok = check_ollama_available()
    print(f"Ollama available: {ollama_ok}")
    if not ollama_ok:
        print("  → Falling back to word-join mode for sentences.")

    # MediaPipe Holistic
    mp_holistic   = mp.solutions.holistic
    mp_drawing    = mp.solutions.drawing_utils
    draw_style_lm = mp.solutions.drawing_styles.get_default_hand_landmarks_style()
    draw_style_cn = mp.solutions.drawing_styles.get_default_hand_connections_style()

    holistic = mp_holistic.Holistic(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera_idx}.")
        sys.exit(1)

    frame_buffer: deque = deque(maxlen=SEQ_LEN)
    words:    list = []
    sentence: str  = ""
    frame_count    = 0
    last_label     = None
    last_conf      = 0.0

    # Ollama runs in a background thread to avoid blocking video
    ollama_lock    = threading.Lock()
    ollama_running = False

    def _run_ollama(word_list: list):
        nonlocal sentence, ollama_running
        result = signs_to_sentence(word_list)
        with ollama_lock:
            sentence = result
            ollama_running = False

    print("Starting webcam. Press Q or ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        # ── Extract landmarks ──────────────────
        left  = _landmarks_to_array(results.left_hand_landmarks)
        right = _landmarks_to_array(results.right_hand_landmarks)
        frame_buffer.append(np.concatenate([left, right]))

        # ── Draw hand skeletons ────────────────
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                draw_style_lm, draw_style_cn,
            )
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                draw_style_lm, draw_style_cn,
            )

        # ── Run classifier every PREDICT_EVERY frames ──
        if frame_count % PREDICT_EVERY == 0:
            label, conf = predict_sign(frame_buffer, model, scaler, label_map)
            last_label  = label
            last_conf   = conf
            if label is not None:
                words.append(label)
                # Trigger Ollama if we have enough words and it's not busy
                with ollama_lock:
                    if len(words) >= SENTENCE_EVERY and not ollama_running:
                        ollama_running = True
                        t = threading.Thread(
                            target=_run_ollama,
                            args=(words.copy(),),
                            daemon=True,
                        )
                        t.start()

        # ── Draw UI ───────────────────────────
        draw_confidence(frame, last_label, last_conf)
        with ollama_lock:
            current_sentence = sentence
        frame = draw_panel(frame, words, current_sentence)

        cv2.imshow("Visionary Hands — ASL Translation", frame)

        # ── Key handling ──────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):   # Q or ESC → quit
            break
        elif key == ord("c"):       # C → clear
            words.clear()
            with ollama_lock:
                sentence = ""
        elif key == ord("s"):       # S → force Ollama now
            with ollama_lock:
                if words and not ollama_running:
                    ollama_running = True
                    t = threading.Thread(
                        target=_run_ollama,
                        args=(words.copy(),),
                        daemon=True,
                    )
                    t.start()

    cap.release()
    holistic.close()
    cv2.destroyAllWindows()
    print("Exited.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visionary Hands — real-time ASL translation."
    )
    parser.add_argument(
        "--model_dir", default="models",
        help="Directory containing transformer_asl.h5, scaler.npz, label_map.json"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera index (default: 0)"
    )
    args = parser.parse_args()

    run(model_dir=args.model_dir, camera_idx=args.camera)
