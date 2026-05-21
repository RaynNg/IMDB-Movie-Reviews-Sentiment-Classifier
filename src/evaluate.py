"""
Các hàm đánh giá mô hình: vẽ loss/accuracy curves, confusion matrix, classification report.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords

OUTPUT_DIR = "outputs"
MAX_LEN = 200


def plot_training_history(history, save_path: str = None) -> None:
    """Vẽ Loss curve + Accuracy curve."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["loss"], label="Train Loss")
    ax1.plot(history.history["val_loss"], label="Val Loss")
    ax1.set_title("Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(history.history["accuracy"], label="Train Acc")
    ax2.plot(history.history["val_accuracy"], label="Val Acc")
    ax2.set_title("Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion_matrix(y_true, y_pred, save_path: str = None) -> None:
    """Vẽ confusion matrix dạng heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


def save_classification_report(y_true, y_pred, save_path: str) -> str:
    """In và lưu classification report."""
    report = classification_report(
        y_true, y_pred, target_names=["Negative", "Positive"]
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    return report


def predict_sentiment(text: str, model, tokenizer, clean_fn, max_len: int = MAX_LEN) -> str:
    """Dự đoán cảm xúc 1 câu văn bản — PHẢI áp dụng đúng pipeline như lúc train."""
    # 1. Clean
    cleaned = clean_fn(text)
    # 2. Loại stopwords (khớp với preprocess_dataframe lúc train)
    stop_words = set(stopwords.words("english"))
    tokens = [t for t in cleaned.split() if t not in stop_words]
    cleaned = " ".join(tokens)
    # 3. Tokenize + pad
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
    score = float(model.predict(padded, verbose=0)[0][0])
    label = "POSITIVE" if score > 0.5 else "NEGATIVE"
    return f"{label} (score: {score:.4f})"
