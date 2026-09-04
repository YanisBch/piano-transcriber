# Piano Transcriber (Audio-to-MIDI)

> Music Transcription system for piano using Deep Learning (PyTorch) and Digital Signal Processing (Constant-Q Transform).

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![DSP](https://img.shields.io/badge/DSP-Librosa-green.svg)](https://librosa.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Overview

This repository provides an audio processing and deep learning designed to transcribe audio of piano(`.wav`) into MIDI files (`.mid`).

By framing transcription as a **multi-label frame classification task**, the model analyzes an audio spectrogram and predicts the activation of the 88 piano keys.

---

## 🏗️ System Architecture

```text
[ Raw Audio (.wav) ]
              │
              ▼  (Librosa CQT: fs = 16 kHz, hop_length = 512)
[ Constant-Q Transform Spectrogram: 88 x T Matrix ]
              │
              ▼  (PyTorch 2D CNN with spatial preservation)
[ Raw Logits ──► Sigmoid Activation ──► Decision Threshold (τ = 0.30) ]
              │
              ▼  (Binary Piano Roll Matrix: 88 x T)
[ Vector-to-Event Parser & Duration Filtering (pretty_midi) ]
              │
              ▼
[ MIDI File (.mid) ]
```

---

## 🏋️ Training Setup & Infrastructure of data

The model was trained using **Google Colab** on a **T4 GPU** paired with ~12.7 GB of RAM.

### Dataset Scale & Splitting

The train was done on a large-scale collection of approximately **80 hours of piano audio** which came from the MAESTRO dataset

- **Total Segment Volume:** **30,376 uniform slices** of 10 seconds each (T = 313 frames at 31.25fps)
- **Data Partitioning** **80 percent** of the dataset for **training** and **20 percent** for **evaluation**:g
  - **Training Set:** ~24,300 segments (~67 hours of audio).
  - **Validation Set:** ~6,075 segments (~17 hours of unseen audio).

---

## 📊 Evaluation & Benchmark

The model was evaluated across a test dataset of **211 piano performances** from the MAESTRO

- **Evaluated Volume:** ~14 to 15 hours of continuous music (5000 independent 10-second segments).

### Decision Threshold Optimization

| Threshold ($\tau$) | Precision   | Recall      | F1-Score    | Diagnostic                                                |
| :----------------- | :---------- | :---------- | :---------- | :-------------------------------------------------------- |
| **0.35**           | **37.77 %** | 39.75 %     | 38.73 %     | High precision; rejects low-amplitude note                |
| **0.30**           | 35.61 %     | 42.88 %     | **38.91 %** | **Optimal Operating Point (MaximumF1-Score)**             |
| **0.25**           | 33.28 %     | **45.96 %** | 38.61 %     | High recall; introduces overtone false positives[cite: 1] |

---

## 📁 Repository Structure

```text
piano-transcriber/
├── data/
│   ├── model/
│   │   └── model_best_17
│   ├── processed/
│   │   ├── audio_cqt/
│   │   └── midi_matrix/
│   ├── raw/
│   │   ├── audio/
│   │   └── midi/
│   └── reports/
├── src/
│   ├── audio_to_cqt.py
│   ├── cnn.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── matrix_to_midi.py
│   ├── midi_processing.py
│   ├── preprocess.py
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 Quickstart

### 1. Setup Environment

```bash
# Clone the repository
git clone https://github.com/YanisBch/piano-transcriber.git
cd piano-transcriber

# Set up Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Preprocess Data

```bash
python src/data_prep.py
```

### 3. Run Benchmark Evaluation

```bash
python src/evaluate.py
```

### 4. Transcribe Audio to MIDI

```bash
python src/infer.py
```
