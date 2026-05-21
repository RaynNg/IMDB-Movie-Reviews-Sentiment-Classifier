# 🎬 Sentiment Analysis — IMDB Movie Reviews

> A Deep Learning project that classifies movie reviews as **Positive** or **Negative**, built with an **LSTM + Embedding** architecture on the IMDB 50k reviews dataset. Ships with a **Flask** web demo.

---

## 📌 Project Overview

This is Case Study 2 of a Deep Learning course — an end-to-end **Sentiment Analysis** system:

- **Text processing pipeline** with 5 steps: cleaning → tokenizing → stopword removal → encoding → padding.
- **Multi-layer LSTM** with Embedding, BiLSTM, Dense, Dropout — 9 layers in total.
- **Visual evaluation** via loss/accuracy curves, confusion matrix, classification report.
- **Web demo** that accepts any review and returns the predicted sentiment in real time.

### Tech Stack

| Component | Technology |
|---|---|
| ML Framework | TensorFlow / Keras |
| Data processing | Pandas, NumPy, NLTK |
| Visualization | Matplotlib, Seaborn |
| Evaluation | scikit-learn |
| Web demo | Flask |
| IDE | Jupyter Notebook + VSCode |

---

## 📁 Project Structure

```
sentiment-analysis/
├── README.md                      ← this file
├── requirements.txt
├── app.py                         ← Flask web demo
├── templates/
│   └── index.html                 ← web UI
├── data/
│   └── IMDB Dataset.csv           ← 50k movie reviews
├── notebooks/
│   └── sentiment_analysis.ipynb   ← main notebook (EDA → train → eval)
├── src/
│   ├── preprocess.py              ← text processing pipeline
│   ├── model.py                   ← LSTM architecture
│   └── evaluate.py                ← evaluation & predict helpers
├── models/
│   ├── best_model.h5              ← best trained model
│   └── tokenizer.pkl              ← fitted tokenizer
└── outputs/
    ├── training_history.png
    ├── confusion_matrix.png
    └── classification_report.txt
```

---

## 🏗️ Model Architecture

The model has **9 layers**, designed to capture bidirectional context of each sentence:

| # | Layer | Output Shape | Purpose |
|---|---|---|---|
| 1 | Input | (200,) | Accepts padded sequences |
| 2 | Embedding (10000, 128) | (200, 128) | Learns dense word vectors |
| 3 | Bidirectional LSTM(64) | (128,) | Captures context in both directions |
| 4 | Dropout (0.5) | — | Regularization |
| 5 | Dense (64, ReLU) | (64,) | Non-linear feature combination |
| 6 | Dropout (0.5) | — | Regularization |
| 7 | Dense (32, ReLU) | (32,) | Deeper feature extraction |
| 8 | Dropout (0.3) | — | Regularization |
| 9 | Dense (1, Sigmoid) | (1,) | Probability of Positive class |

- Optimizer: **Adam** (lr = 1e-3)
- Loss: **Binary Crossentropy**
- Callbacks: `EarlyStopping` (patience=5) + `ModelCheckpoint` + `ReduceLROnPlateau`

---

## 📊 Results

### 1. Classification Report

```
              precision    recall  f1-score   support

    Negative       0.85      0.87      0.86      2500
    Positive       0.86      0.85      0.86      2500

    accuracy                           0.86      5000
   macro avg       0.86      0.86      0.86      5000
weighted avg       0.86      0.86      0.86      5000
```

> ✅ **Test Accuracy: 86%** — meets the target (≥ 85%)
> ✅ **Balanced F1-Score** of 0.86 for both classes — no bias toward either side

### 2. Training History

![Training History](outputs/training_history.png)

- Loss decreases steadily and stabilizes after ~6 epochs.
- `EarlyStopping` with `restore_best_weights` automatically picks the best checkpoint based on `val_loss`.
- Mild overfitting is observed (train 97% vs val 88%) — kept under control by Dropout and EarlyStopping.

### 3. Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 2169 (TN) | 331 (FP) |
| **Actual Positive** | 385 (FN) | 2115 (TP) |

- True Negative Rate: **86.8%**
- True Positive Rate: **84.6%**
- FP (331) and FN (385) counts are close → the model is **not biased** toward either class.

---

## 💪 Project Strengths

### 1. Clean, modular pipeline
Every processing step (clean → tokenize → encode → pad → split) is wrapped into a reusable function in `src/preprocess.py`, making it easy to maintain and test.

### 2. Perfect train/inference parity
The same text-processing pipeline is applied both at training time and at inference time (notebook and web app) — avoiding the classic "demo bug" caused by inconsistent preprocessing.

### 3. Strong overfitting control
- 3 Dropout layers with rates 0.3–0.5.
- `EarlyStopping` monitoring `val_loss` with `restore_best_weights=True`.
- `ReduceLROnPlateau` automatically lowers the learning rate when `val_loss` plateaus.

### 4. Multi-angle evaluation
- Goes beyond accuracy — analyzes **per-class** precision, recall, and F1.
- Confusion matrix surfaces potential class bias.
- Loss/accuracy curves help diagnose overfitting vs underfitting.

### 5. Fixed seeds → reproducible results
Setting `np.random.seed(42)` + `tf.random.set_seed(42)` yields consistent runs, making debugging and comparison straightforward.

### 6. Friendly web demo
The Flask UI supports:
- Free-form review input or quick preset examples.
- Visual score, confidence, and a progress bar.
- Model and tokenizer are loaded **once** at server startup, not on every request.

### 7. Well-documented code
Every module has docstrings and inline comments explaining the intent, supporting both learning and academic reporting.

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
Download `IMDB Dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place it in the `data/` folder.

### 3. Train the model (optional — `best_model.h5` is already included)
Open `notebooks/sentiment_analysis.ipynb` → `Kernel → Restart & Run All`.
Training time: ~10–20 minutes on CPU, ~3–5 minutes on GPU.

### 4. Run the web demo
```bash
python app.py
```
Open your browser at **http://localhost:5000**.

---

## 📚 References

- IMDB Dataset: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- Keras LSTM docs: https://keras.io/api/layers/recurrent_layers/lstm/
- Sentiment Analysis with LSTM — TensorFlow tutorial: https://www.tensorflow.org/text/tutorials/text_classification_rnn
