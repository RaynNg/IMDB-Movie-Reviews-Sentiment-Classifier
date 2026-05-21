"""
Flask web app demo mô hình Sentiment Analysis.
Chạy: python app.py  →  mở http://localhost:5000
"""

import os
import sys
import pickle

import pandas as pd
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model

# Thêm src vào path để import được preprocess/evaluate
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from preprocess import (
    preprocess_dataframe,
    build_tokenizer,
    split_data,
    clean_text,
)
from evaluate import predict_sentiment

MODEL_PATH = "models/best_model.h5"
TOKENIZER_PATH = "models/tokenizer.pkl"
DATA_PATH = "data/IMDB Dataset.csv"

app = Flask(__name__)

# Load model + tokenizer 1 lần khi start server
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)

if os.path.exists(TOKENIZER_PATH):
    print("[INFO] Loading tokenizer từ file pickle...")
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
else:
    print("[INFO] Chưa có tokenizer.pkl → fit lại từ dataset (chậm ~30s)...")
    df = pd.read_csv(DATA_PATH)
    df = preprocess_dataframe(df)
    X = df["clean_review"].values
    y = df["label"].values
    X_train, _, _, _, _, _ = split_data(X, y)
    tokenizer = build_tokenizer(X_train)
    os.makedirs("models", exist_ok=True)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    print("[INFO] Đã lưu tokenizer.pkl")

print("[INFO] Sẵn sàng nhận request.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Vui lòng nhập nội dung review"}), 400

    result = predict_sentiment(text, model, tokenizer, clean_text)
    # result có dạng: "POSITIVE (score: 0.8421)"
    label = result.split(" ")[0]
    score = float(result.split("score: ")[1].rstrip(")"))

    return jsonify({
        "label": label,
        "score": score,
        "confidence": f"{max(score, 1 - score) * 100:.1f}%",
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
