# Cancer Cell Classification

Simple binary classification of cancer cells (malignant vs benign) using a deep neural network in **TensorFlow/Keras**.

## Dataset

[Wisconsin Breast Cancer Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) — 569 samples, 30 features measured from digitized cell nuclei images.

- **0** = Malignant (cancerous)
- **1** = Benign (non-cancerous)

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python train.py
```

This will:
1. Load and split the data (80/20)
2. Train a simple 3-layer neural network
3. Print accuracy and classification report
4. Save the model to `models/cancer_model.keras`
5. Save training curves to `outputs/training_history.png`

## Model

```
Input (30 features)
  → Dense(64, relu) → Dropout(0.3)
  → Dense(32, relu) → Dropout(0.2)
  → Dense(1, sigmoid)
```

## Tech Stack

Python · TensorFlow · scikit-learn · NumPy · Matplotlib
