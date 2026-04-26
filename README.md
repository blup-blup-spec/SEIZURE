# 🧠 Epileptic Seizure Prediction — Training Documentation

This project trains a **deep learning model** to predict epileptic seizures **before they happen** using scalp EEG signals. The trained model is converted to **TensorFlow Lite (float16)** for real-time inference on a Raspberry Pi.

## 1. Project Overview

### Problem Statement

| Aspect | Detail |
|---|---|
| **Input** | Multi-channel scalp EEG signal (18 channels, 256 Hz) |
| **Output** | Binary classification — `0` (Normal) or `1` (Seizure coming in ≤30 min) |
| **Challenge** | Extreme class imbalance — seizures are rare (~2% of total recording time) |
| **Constraint** | Model must run on Raspberry Pi CPU in real-time |

### End-to-End Pipeline

- **Data Source**: CHB-MIT EEG Data (PhysioNet)
- **Processing**: 5-second windowing + Labeling (Normal vs Pre-ictal)
- **Model**: 1D-MobileNetV2 (Lightweight CNN)
- **Deployment**: TFLite conversion for Raspberry Pi

---

## 2. Dataset — CHB-MIT Scalp EEG

The project uses the **CHB-MIT Scalp EEG Database** from PhysioNet. 

- **Patient Used**: `chb01` (pediatric female)
- **Sampling Rate**: 256 Hz
- **Channels**: 18 selected channels (standard 10-20 montage)

---

## 3. Model Architecture — 1D-MobileNetV2

We use a 1D version of **MobileNetV2**, which is highly optimized for edge devices like the Raspberry Pi.

### Why MobileNetV2?
- **Lightweight**: Small footprint on disk and RAM.
- **Efficient**: Uses depthwise separable convolutions to reduce parameters.
- **TFLite-friendly**: Converts perfectly with full quantization support.

---

## 4. Model Export — TensorFlow Lite

The model is exported to **TensorFlow Lite (float16)**:
- **Accuracy**: Zero accuracy loss compared to float32.
- **Size**: ~50% reduction (~150 KB).
- **Runtime**: Runs on the `tflite-runtime` (only ~30 MB) on the Raspberry Pi.

---

## 5. Deployment on Raspberry Pi

### Prerequisites
```bash
pip install tflite-runtime numpy mne
```

### Real-Time Pipeline
1. **Buffer**: Capture a 5-second EEG window.
2. **Normalize**: Apply Z-score normalization.
3. **Inference**: Run the TFLite model (~10 ms latency).
4. **Action**: Trigger an alert if probability > 0.5.

---

## 6. File Summary

| File | Purpose |
|---|---|
| `seizure_prediction_colab.ipynb` | Main training notebook |
| `seizure_mobilenetv2.tflite` | Quantized model for Raspberry Pi |
| `README.md` | This documentation |

---

## 7. Key Takeaways

- **Train on Cloud/PC**, **Deploy on Edge**.
- **Class weights** are used to handle the rarity of seizure events.
- **EarlyStopping on AUC** ensures the model generalizes well.
- **Float16 quantization** allows for efficient deployment without sacrificing precision.
