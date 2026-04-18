# Guitar Chord Classification Model 🎸🎶

This project implements a TimeDistributed Convolutional Neural Network (CNN) with a custom Attention mechanism for classifying guitar chords from audio recordings. The model processes audio files into segmented mel spectrograms, trains on augmented data, and includes a live interactive Streamlit web application.

## Key Features

- **Automated Dataset Download**: Uses Kagglehub to pull the `fabianavinci/guitar-chords-v3` dataset.
- **Audio Preprocessing Engine**: Extracts 1-second segments, applies on-the-fly data augmentation (random noise, pitch shifts), and generates power-in-db Mel Spectrograms.
- **Robust Model Architecture**: A TimeDistributed CNN layered with Custom Attention explicitly designed to assess zero-padded short audio segments sequentially.
- **Real-Time Streamlit UI**: A ready-to-use live UI that records audio via webcam/microphone and performs continuous live inference.
- **Cross-Platform Readiness**: Model exports to `.keras`, `.h5`, and `.tflite`, making it primed for integration into environments like Flutter, Android, or iOS.

## Project Structure

```
.
├── app/                        # Streamlit user interface source code
│   ├── assets/                 # Custom CSS
│   ├── components/             # UI components
│   ├── utils/                  # Audio buffering and Model logic
│   └── main.py                 # Streamlit application entry point
├── models/                     # Saved outputs and best models (.keras)
├── classify_chords.ipynb       # Contains the full deep learning pipeline (Preprocessing, Training, Exporting)
└── requirements.txt            # Python dependencies
```

## Setup & Installation

1. Create a virtual environment (optional but recommended):

```bash
python -m venv venv
source venv/bin/activate  # Mac/Linux
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Training & Exporting the Model

The entire modeling pipeline is documented and executed in `classify_chords.ipynb`. Launch Jupyter Notebook to:

- Download the dataset directly inside the notebook.
- Extract audio fragments and compute their Mel spectrograms.
- Train the `TimeDistributed` CNN. Uses the Adam optimizer, equipped with dynamic learning rate reductions and early stopping.
- Evaluate performance metrics: Accuracy, Precision, Recall, and AUC.
- Export models to portable formats (`guitar_chord_model.keras` and converted `guitar_chord_model.tflite`).

### 2. Live Streamlit App (UI)

The repository contains a web application built with Streamlit to interactively test the model with live audio inputs from your microphone.

Run the web app locally:

```bash
streamlit run app/main.py
```

The app streams 1-second audio clips sequentially, extracts features through a `MelBuffer`, and predicts chords using the pre-trained `.keras` model, returning confidence scores via an intuitive user interface.

## Model Architecture

The custom `TimeDistributed` Convolutional Neural Network consists of ~614,000 parameters and is designed explicitly to handle variable-length audio padded to 8 segments.

**Layer Breakdown:**

1. **Input:** `(None, 8, 128, 63, 1)` — Max 8 segments of 1-second duration (128 Mel bands × 63 frames).
2. **Batch Normalization** — Normalize the input spectrograms.
3. **TimeDistributed CNN** — A shared CNN processes each of the 8 segments individually, condensing spatial features into a `(None, 8, 256)` dense tensor.
4. **Custom Attention Mechanism** — Calculates importance scores (`Dense` -> `Softmax`) for each segment. Uses a boolean `Lambda` mask to aggressively ignore/zero-out any padded empty segments.
5. **Weighted Aggregation** — Multiplies attention weights with the CNN representations and summarizes them.
6. **Classification Head** — Funneled through `Dense(128)` and `Dense(64)` layers (each with `Dropout`) down to an 8-class softmax prediction.

## Evaluation & Metrics

The model achieved solid scores over the ~320 testing samples spanning 8 chord classes (`Am`, `Bb`, `Bdim`, `C`, `Dm`, `Em`, `F`, `G`).

**Overall Performance:**

- **Accuracy:** 80.62%
- **Precision:** 89.82%
- **Recall:** 77.19%
- **AUC:** 95.77%
- **Loss:** 0.7402

### Classification Report

A breakdown of performance metrics specifically tied to each chord class representation mapping:

| Chord     | Precision | Recall | F1-Score | Support |
| :-------- | :-------- | :----- | :------- | :------ |
| **Am**    | 0.72      | 0.78   | 0.75     | 40      |
| **Bb**    | 0.77      | 0.85   | 0.81     | 40      |
| **Bdim**  | 0.87      | 0.68   | 0.76     | 40      |
| **C**     | 0.75      | 0.90   | 0.82     | 40      |
| **Dm**    | 0.80      | 0.88   | 0.83     | 40      |
| **Em**    | 0.89      | 0.80   | 0.84     | 40      |
| **F**     | 0.94      | 0.80   | 0.86     | 40      |
| **G**     | 0.78      | 0.78   | 0.78     | 40      |
| _Overall_ | _0.81_    | _0.81_ | _0.81_   | _320_   |
