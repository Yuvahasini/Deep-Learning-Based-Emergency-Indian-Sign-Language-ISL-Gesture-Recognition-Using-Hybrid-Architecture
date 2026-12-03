# Deep Learning-Based Emergency Indian Sign Language (ISL) Gesture Recognition Using Hybrid Architecture

A deep learning system for recognizing **emergency-related Indian Sign Language (ISL) gestures** from images and live webcam frames, featuring a baseline **InceptionV3** transfer-learning model and a hybrid **InceptionV3 + BiLSTM + BiGRU** architecture with **Grad-CAM** visual explainability.

---

## Overview

Emergency communication barriers for Deaf and hard-of-hearing individuals can be critical when immediate assistance is required. This project classifies **6 emergency and status ISL gesture classes** from RGB images (`224 × 224`) using:

1. **Baseline Model (`isl.ipynb`)**: Frozen `InceptionV3` (ImageNet weights) with a `Flatten` + `Dense` softmax classification head.
2. **Hybrid Architecture (`isl_updated (1).ipynb`)**: Frozen `InceptionV3` spatial feature extractor reshaped into sequential feature tokens, reduced via `TimeDistributed(Dense)`, processed in parallel by **Bidirectional LSTM** and **Bidirectional GRU** branches, and fused for final classification (`InceptionV3_BiLSTM_BiGRU`).

---

## Gesture Classes & Dataset

The models are trained and evaluated on **6 classes**:

- `Alone`
- `Call`
- `I_m Good`
- `Pain`
- `not fine`
- `ok fine`

Dataset split used in the notebooks:
- **Training set**: `2,900` images across 6 classes
- **Test / Validation set**: `720` images across 6 classes
- **Split ratio**: `80%` train / `20%` test (generated via `split_dataset.py` with `random_state=42`)

---

## Repository Structure

| File | Description |
| --- | --- |
| [`split_dataset.py`](split_dataset.py) | Splits raw class-wise image folders into `train/` (80%) and `test/` (20%) directories using `scikit-learn`. |
| [`isl.ipynb`](isl.ipynb) | Baseline Google Colab notebook using `InceptionV3` transfer learning, confusion matrix evaluation, and model/label export (`isl_model.h5`, `labels.json`). |
| [`isl_updated (1).ipynb`](isl_updated%20(1).ipynb) | Hybrid `InceptionV3_BiLSTM_BiGRU` Colab notebook with callbacks, confusion matrix cells, OpenCV/CLAHE preprocessing, top-k inference, Grad-CAM visualization, and Colab webcam live prediction. |
| [`README.md`](README.md) | Project documentation. |

> **Note:** [`project.ipynb`](project.ipynb) and [`project (1).ipynb`](project%20(1).ipynb) are also present in the repository but contain unrelated experiments (automotive purchase classification and ERA5 climate data processing).

---

## Model Architectures

### 1. Baseline: `InceptionV3` (`isl.ipynb`)
- **Backbone**: `InceptionV3(input_shape=(224, 224, 3), weights='imagenet', include_top=False)` (all layers frozen)
- **Head**: `Flatten()` → `Dense(6, activation='softmax')`
- **Parameters**: `22,109,990` total (`307,206` trainable, `21,802,784` non-trainable)
- **Training**: `Adam` optimizer, `categorical_crossentropy` loss, batch size `16`, `10` epochs
- **Saved Output**: `isl_model.h5` and `labels.json`
- **Recorded Colab Run**: Reached `1.0000` training and `1.0000` validation accuracy within 10 epochs (GPU).

### 2. Hybrid: `InceptionV3_BiLSTM_BiGRU` (`isl_updated (1).ipynb`)
```text
Input (224 × 224 × 3)
   │
   ▼
InceptionV3 Backbone (ImageNet, frozen)
   │
   ▼
Lambda (to_sequence): reshape (B, H, W, C) → (B, H*W, C)
   │
   ▼
TimeDistributed(Dense(512, activation="relu"))
   │
   ├──────────────────────────┐
   ▼                          ▼
Bidirectional(LSTM(256))   Bidirectional(GRU(256))
   │                          │
   └──────────┬───────────────┘
              ▼
         Concatenate
              │
              ▼
   Dropout(0.4) → Dense(512, relu) → Dropout(0.3) → Dense(6, softmax)
```

- **Parameters**: `26,137,382` total (`4,334,598` trainable, `21,802,784` non-trainable)
- **Training Setup**:
  - Optimizer: `Adam(learning_rate=1e-4)`
  - Loss: `categorical_crossentropy`
  - Batch size: `16`, planned `10` epochs
  - Callbacks: `ModelCheckpoint` (`val_accuracy`, `save_best_only=True`), `ReduceLROnPlateau` (`factor=0.5`, `patience=3`), `EarlyStopping` (`patience=6`, `restore_best_weights=True`)
- **Saved Output**: `isl_model_lstm_gru.h5` and `labels.json`
- **Recorded Colab Run**: Reached `1.0000` training accuracy and `1.0000` validation accuracy (`val_loss: 1.6219e-05`) by Epoch 7 (execution in the uploaded notebook stopped during Epoch 8 on CPU).

---

## Features in the Hybrid Notebook

- **Data Augmentation**: Rescaling (`1./255`), shear (`0.2`), zoom (`0.2`), and horizontal flip via `ImageDataGenerator`.
- **Custom Serialization Support**: Registers `to_sequence` with `@tf.keras.utils.register_keras_serializable()` so saved `.h5` models reload cleanly via `load_model`.
- **OpenCV Inference & Optional CLAHE**: `preprocess_opencv()` and `predict_topk()` support single-image inference with optional LAB-space CLAHE contrast enhancement.
- **Grad-CAM Explainability**: `make_gradcam_heatmap()` and `show_gradcam()` visualize class activation overlays on `InceptionV3` layer `mixed10`.
- **Live Webcam Prediction (Colab)**: `take_photo()` and `predict_live_frame()` capture webcam frames in Google Colab and display predicted gesture labels with confidence scores.

---

## Getting Started

### Prerequisites
- Python 3.x (notebooks were run with TensorFlow `2.19.0`)
- Dependencies:
  - `tensorflow`
  - `scikit-learn`
  - `numpy`
  - `matplotlib`
  - `opencv-python`

### 1. Prepare the Dataset
Organize your raw dataset into one directory per gesture class (e.g., `Alone/`, `Call/`, `I_m Good/`, `Pain/`, `not fine/`, `ok fine/`), update `data_dir` in [`split_dataset.py`](split_dataset.py), and run:

```bash
python split_dataset.py
```

This creates `train/` (80%) and `test/` (20%) subdirectories inside `data_dir`.

### 2. Train & Evaluate in Google Colab
1. Upload the generated `Dataset/train` and `Dataset/test` folders to Google Drive (`/content/drive/MyDrive/Dataset/`), or update `TRAIN_PATH` / `TEST_PATH` to match your local or Drive path.
2. Open [`isl_updated (1).ipynb`](isl_updated%20(1).ipynb) (hybrid model) or [`isl.ipynb`](isl.ipynb) (baseline model) in Google Colab (GPU runtime recommended).
3. Run the cells sequentially to train, save the model & `labels.json`, generate confusion matrices, and test single-image Grad-CAM or live webcam predictions.

### 3. Loading the Saved Hybrid Model
Because `InceptionV3_BiLSTM_BiGRU` uses a custom `Lambda` function (`to_sequence`), register `to_sequence` before calling `load_model`:

```python
import tensorflow as tf
from tensorflow.keras.models import load_model

@tf.keras.utils.register_keras_serializable()
def to_sequence(x):
    shape = tf.shape(x)
    return tf.reshape(x, (shape[0], shape[1] * shape[2], shape[3]))

model = load_model("isl_model_lstm_gru.h5")
```
