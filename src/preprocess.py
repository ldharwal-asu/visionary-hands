"""
Preprocessing Pipeline: WLASL Video → Landmark Arrays
=======================================================
Converts raw ASL video clips into fixed-length (30, 126) NumPy arrays:
  1. Load video frames with OpenCV
  2. Extract left + right hand landmarks via MediaPipe Holistic
  3. Wrist-normalize each hand (subtract landmark[0])
  4. Smooth with Savitzky-Golay filter (window=5, polyorder=2)
  5. Resample to exactly SEQ_LEN=30 frames via linear interpolation
  6. Pad missing hands with zeros

Outputs:
  data/processed/{train,val,test}/X.npy  shape (N, 30, 126)
  data/processed/{train,val,test}/y.npy  shape (N,)
  models/label_map.json                  {str(idx): "WORD", ...}

Usage:
    python -m src.preprocess \\
        --json    data/nslt_100.json \\
        --video_dir data/raw/videos \\
        --out_dir   data/processed \\
        --seq_len   30
"""

import os
import json
import argparse
import numpy as np
import cv2
import mediapipe as mp
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from tqdm import tqdm

SEQ_LEN = 30
FEATURE_DIM = 126       # 21 landmarks × 2 hands × 3 coords (x, y, z)
WRIST_IDX = 0           # MediaPipe hand landmark index for the wrist

_holistic = None


def _get_holistic():
    """Lazy-initialize a shared MediaPipe Holistic instance."""
    global _holistic
    if _holistic is None:
        _holistic = mp.solutions.holistic.Holistic(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    return _holistic


def _landmarks_to_array(hand_landmarks) -> np.ndarray:
    """Convert a MediaPipe hand landmark object to a (63,) float32 array.

    Normalizes all 21 landmarks relative to the wrist (landmark 0)
    for position invariance.

    Returns zeros if hand_landmarks is None.
    """
    if hand_landmarks is None:
        return np.zeros(63, dtype=np.float32)

    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )  # (21, 3)

    # Wrist-relative normalization
    wrist = coords[WRIST_IDX]
    coords -= wrist
    return coords.flatten()  # (63,)


def extract_landmarks(video_path: str) -> np.ndarray | None:
    """Extract per-frame hand landmarks from a video file.

    Args:
        video_path: Path to the .mp4 / .avi video clip.

    Returns:
        NumPy array of shape (n_frames, 126), or None if the video
        cannot be read or has fewer than 2 usable frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    holistic = _get_holistic()
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        left = _landmarks_to_array(results.left_hand_landmarks)
        right = _landmarks_to_array(results.right_hand_landmarks)
        frames.append(np.concatenate([left, right]))  # (126,)

    cap.release()

    if len(frames) < 2:
        return None

    return np.stack(frames, axis=0).astype(np.float32)  # (T, 126)


def smooth_sequence(seq: np.ndarray, window: int = 5, polyorder: int = 2) -> np.ndarray:
    """Apply Savitzky-Golay filter along the temporal axis.

    Args:
        seq:       Array of shape (T, F).
        window:    Filter window length (must be odd and <= T).
        polyorder: Polynomial order for the filter.

    Returns:
        Smoothed array of the same shape.
    """
    t = seq.shape[0]
    # Ensure window is odd and does not exceed sequence length
    w = min(window, t)
    if w % 2 == 0:
        w -= 1
    if w < 3:
        return seq  # too short to smooth
    return savgol_filter(seq, window_length=w, polyorder=min(polyorder, w - 1), axis=0)


def resize_sequence(seq: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    """Resample a variable-length sequence to a fixed target length.

    Uses linear interpolation along the temporal axis.

    Args:
        seq:        Array of shape (T, F).
        target_len: Desired output length.

    Returns:
        Array of shape (target_len, F).
    """
    t = seq.shape[0]
    if t == target_len:
        return seq

    src_idx = np.linspace(0, t - 1, t)
    tgt_idx = np.linspace(0, t - 1, target_len)
    interpolator = interp1d(src_idx, seq, axis=0, kind="linear")
    return interpolator(tgt_idx).astype(np.float32)


def process_video(video_path: str, seq_len: int = SEQ_LEN) -> np.ndarray | None:
    """Full preprocessing pipeline for a single video.

    Returns array of shape (seq_len, 126) or None on failure.
    """
    raw = extract_landmarks(video_path)
    if raw is None:
        return None

    smoothed = smooth_sequence(raw)
    resized = resize_sequence(smoothed, target_len=seq_len)
    return resized


def _parse_wlasl_json(json_path: str):
    """Parse the WLASL nslt_100.json annotation file.

    Expected format:
        {
          "<video_id>": {
              "action": [<class_idx>, <instance_idx>],
              "split": "train" | "val" | "test"
          },
          ...
        }

    Returns:
        split_map: dict mapping split name → list of (video_id, class_idx)
        label_map: dict mapping class_idx → label string (word)
                   (populated from the JSON if a "labels" key exists,
                    otherwise uses str(idx) as placeholder)
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    # Some WLASL distributions wrap data under "nslt" key
    if "nslt" in data:
        data = data["nslt"]

    split_map = {"train": [], "val": [], "test": []}
    class_set = set()

    for video_id, info in data.items():
        action = info.get("action", [])
        split = info.get("split", "train")
        if not action:
            continue
        class_idx = int(action[0])
        split = split if split in split_map else "train"
        split_map[split].append((video_id, class_idx))
        class_set.add(class_idx)

    # Build label map: int → "WORD_<idx>" placeholder
    # Replace with actual word labels if you have a separate labels file
    sorted_classes = sorted(class_set)
    label_map = {idx: f"SIGN_{idx:03d}" for idx in sorted_classes}

    return split_map, label_map


def _find_video(video_dir: str, video_id: str) -> str | None:
    """Search for a video file by ID, trying common extensions."""
    for ext in (".mp4", ".avi", ".mov", ".webm"):
        path = os.path.join(video_dir, f"{video_id}{ext}")
        if os.path.isfile(path):
            return path
    # Also check one level of subdirectory
    for entry in os.scandir(video_dir):
        if entry.is_dir():
            for ext in (".mp4", ".avi", ".mov", ".webm"):
                path = os.path.join(entry.path, f"{video_id}{ext}")
                if os.path.isfile(path):
                    return path
    return None


def build_dataset(
    json_path: str,
    video_dir: str,
    out_dir: str,
    seq_len: int = SEQ_LEN,
    label_map_path: str = "models/label_map.json",
):
    """Process all WLASL videos and save .npy arrays.

    Args:
        json_path:      Path to nslt_100.json.
        video_dir:      Root directory containing video files.
        out_dir:        Output directory for processed splits.
        seq_len:        Target sequence length.
        label_map_path: Where to save the label_map.json.
    """
    split_map, label_map = _parse_wlasl_json(json_path)

    # Save label map (string keys for JSON compatibility)
    os.makedirs(os.path.dirname(label_map_path), exist_ok=True)
    str_label_map = {str(k): v for k, v in label_map.items()}
    with open(label_map_path, "w") as f:
        json.dump(str_label_map, f, indent=2)
    print(f"Saved label map ({len(label_map)} classes) → {label_map_path}")

    for split, entries in split_map.items():
        split_dir = os.path.join(out_dir, split)
        os.makedirs(split_dir, exist_ok=True)

        X_list, y_list = [], []
        skipped = 0

        for video_id, class_idx in tqdm(entries, desc=f"Processing {split}"):
            video_path = _find_video(video_dir, video_id)
            if video_path is None:
                skipped += 1
                continue

            arr = process_video(video_path, seq_len=seq_len)
            if arr is None:
                skipped += 1
                continue

            X_list.append(arr)
            y_list.append(class_idx)

        if not X_list:
            print(f"[{split}] No valid videos found — skipping.")
            continue

        X = np.stack(X_list, axis=0)  # (N, seq_len, 126)
        y = np.array(y_list, dtype=np.int32)  # (N,)

        np.save(os.path.join(split_dir, "X.npy"), X)
        np.save(os.path.join(split_dir, "y.npy"), y)

        print(
            f"[{split}] Saved {len(X_list)} samples "
            f"(skipped {skipped}) → X{X.shape}, y{y.shape}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess WLASL videos to landmark arrays."
    )
    parser.add_argument(
        "--json", default="data/nslt_100.json",
        help="Path to WLASL annotation JSON (default: data/nslt_100.json)"
    )
    parser.add_argument(
        "--video_dir", default="data/raw/videos",
        help="Root directory containing video files"
    )
    parser.add_argument(
        "--out_dir", default="data/processed",
        help="Output directory for .npy arrays"
    )
    parser.add_argument(
        "--seq_len", type=int, default=SEQ_LEN,
        help=f"Target sequence length (default: {SEQ_LEN})"
    )
    parser.add_argument(
        "--label_map", default="models/label_map.json",
        help="Where to save label_map.json"
    )
    args = parser.parse_args()

    build_dataset(
        json_path=args.json,
        video_dir=args.video_dir,
        out_dir=args.out_dir,
        seq_len=args.seq_len,
        label_map_path=args.label_map,
    )
