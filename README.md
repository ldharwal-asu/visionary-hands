# Visionary Hands 🤟

**Real-time American Sign Language (ASL) to English translation**
MediaPipe landmarks → Transformer classifier → Ollama LLM

---

## Pipeline Overview

```
Webcam (OpenCV)
  └─ MediaPipe Holistic  ──→  126 hand landmarks per frame
       └─ Wrist-normalize + Savitzky-Golay smooth
            └─ Resample to 30 frames
                 └─ Transformer Encoder (2 blocks, d=128)
                      └─ Prediction (top-1 ≥ 60% confidence)
                           └─ Ollama llama3  ──→  English sentence
```

---

## Quickstart

### 1 — Clone & install dependencies

```bash
git clone https://github.com/ldharwal-asu/visionary-hands.git
cd visionary-hands
python -m venv venv && source venv/bin/activate

# Standard (Linux / Windows / Intel Mac)
pip install -r requirements.txt

# macOS Apple Silicon (M1/M2/M3) — replace tensorflow line
pip install tensorflow-macos tensorflow-metal
pip install opencv-python mediapipe scipy scikit-learn \
            matplotlib seaborn pandas tqdm requests
```

### 2 — Install and start Ollama (optional but recommended)

```bash
# Download from https://ollama.com/download  or via brew:
brew install ollama

# Pull the language model (~4 GB)
ollama pull llama3

# Start the server (auto-starts on macOS after installation)
ollama serve
```

> **Without Ollama**: the app still runs and translates signs — it just joins words
> with spaces instead of generating a grammatical sentence.

### 3 — Download the WLASL dataset

```
Dataset : WLASL (Word-Level American Sign Language)
URL     : https://dxli94.github.io/WLASL/
Subset  : WLASL100 (100 most frequent signs, ~2,000 videos)
```

After downloading, place files as:
```
data/
├── nslt_100.json          # annotation file from WLASL repo
└── raw/
    └── videos/            # all .mp4 video clips
        ├── 00001.mp4
        └── ...
```

### 4 — Preprocess

```bash
python -m src.preprocess \
    --json      data/nslt_100.json \
    --video_dir data/raw/videos \
    --out_dir   data/processed \
    --seq_len   30
```

Outputs:
```
data/processed/{train,val,test}/X.npy   # (N, 30, 126)
data/processed/{train,val,test}/y.npy   # (N,)
models/label_map.json                   # {"0": "BOOK", "1": "DRINK", ...}
```

### 5 — Train

```bash
python -m src.train \
    --data_dir   data/processed \
    --model_dir  models \
    --epochs     100 \
    --batch_size 32
```

Saved artefacts:
| File | Description |
|------|-------------|
| `models/transformer_asl.h5` | Best model weights (val accuracy) |
| `models/scaler.npz` | StandardScaler mean + scale |
| `training_history.png` | Loss / accuracy curves |

### 6 — Evaluate

```bash
python -m src.evaluate \
    --data_dir  data/processed \
    --model_dir models \
    --split     test
```

Prints top-1 / top-5 accuracy + per-class F1. Saves `confusion_matrix.png`.

### 7 — Run the live demo

```bash
python app.py --model_dir models --camera 0
```

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `C` | Clear word list and sentence |
| `S` | Force-send current words to Ollama now |

---

## Project Structure

```
visionary-hands/
├── app.py                  Real-time webcam application
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── model.py            TransformerBlock + build_model()
│   ├── preprocess.py       Video → landmark arrays
│   ├── train.py            Training loop + scaler
│   ├── evaluate.py         Metrics + confusion matrix
│   └── ollama_client.py    LLM sentence builder
├── models/
│   └── label_map.json      Sign index → word mapping
└── data/
    ├── raw/videos/         Raw video clips (not tracked in git)
    └── processed/          .npy arrays (not tracked in git)
```

---

## Model Architecture

```
Input (30, 126)
  → Dense(128)                          # linear projection
  → + Positional Encoding (sine-cosine)
  → TransformerBlock × 2                # MHA + FFN + LayerNorm
  → GlobalAveragePooling1D
  → Dense(64, relu) → Dropout(0.3)
  → Dense(n_classes, softmax)
```

Trainable parameters: ~420 K (lightweight enough for real-time inference).

---

## Technical Design Decisions

| Decision | Rationale |
|----------|-----------|
| MediaPipe Holistic | Single-shot full-body model; hand landmarks are highly reliable |
| Wrist normalization | Removes position bias; makes signs translation-invariant |
| Savitzky-Golay smoothing | Reduces jitter without phase shift (vs. simple moving average) |
| 30-frame window @ 30 FPS | 1-second temporal context balances responsiveness and accuracy |
| Transformer encoder | Superior temporal modelling vs LSTM; parallelizable training |
| StandardScaler per-feature | Prevents high-variance landmarks from dominating attention |
| Ollama (local LLM) | Zero cost, no API key, privacy-preserving, works offline |
| Graceful Ollama fallback | App remains functional without the LLM running |

---

## Testing Protocol

### Unit tests
```bash
# Verify model builds and forward pass works
python -c "
from src.model import build_model
m = build_model(100)
import numpy as np
dummy = np.random.randn(4, 30, 126).astype('float32')
out = m.predict(dummy, verbose=0)
assert out.shape == (4, 100), f'Unexpected output shape: {out.shape}'
print('Model unit test PASSED')
"

# Verify Ollama client fallback
python -c "
from src.ollama_client import signs_to_sentence
result = signs_to_sentence(['HELLO', 'WORLD'])
assert isinstance(result, str) and len(result) > 0
print('Ollama client test PASSED:', result)
"
```

### Integration test
```bash
# Preprocess a single test video (replace path as needed)
python -c "
from src.preprocess import process_video
arr = process_video('data/raw/videos/00001.mp4')
print('Preprocess test PASSED, shape:', arr.shape if arr is not None else 'None')
"
```

### Latency test (after training)
```bash
python -c "
import time, numpy as np, tensorflow as tf
from src.model import TransformerBlock
m = tf.keras.models.load_model(
    'models/transformer_asl.h5',
    custom_objects={'TransformerBlock': TransformerBlock}
)
dummy = np.random.randn(1, 30, 126).astype('float32')
# Warm-up
m.predict(dummy, verbose=0)
# Benchmark
t0 = time.perf_counter()
for _ in range(100):
    m.predict(dummy, verbose=0)
print(f'Avg inference: {(time.perf_counter()-t0)*10:.1f} ms/frame')
"
```

Target: < 33 ms per prediction (fits within one 30 FPS frame budget).

---

## Limitations

- **ASL only** — trained on WLASL; will not generalize to BSL, ISL, or other sign languages.
- **Single signer** — multi-person scenarios are not handled.
- **Not a legal interpreter replacement** — accuracy may be insufficient for medical, legal, or safety-critical contexts.
- **Requires good lighting** — MediaPipe hand detection degrades in low-light conditions.
- **Static gestures** — fingerspelling and classifiers with complex movement paths may have lower accuracy.

---

## Acknowledgements

- **WLASL Dataset** — Dongxu Li et al., [WLASL: A Large-scale Dataset for Word-Level American Sign Language](https://dxli94.github.io/WLASL/) (WACV 2020)
- **MediaPipe** — Google LLC
- **Ollama** — https://ollama.com
- **SignSense** — DEV-D-GR8/SignSense (architectural inspiration for real-time landmark pipeline)

---

*Visionary Hands — Capstone Project, Arizona State University*
