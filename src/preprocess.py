"""
Pipeline xử lý text cho Sentiment Analysis (IMDB Dataset).
Thứ tự: clean -> tokenize (bỏ stopwords) -> encode nhãn -> Tokenizer + Padding -> split.
"""

import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Hyper-parameters cho pipeline
VOCAB_SIZE = 10000
MAX_LEN = 200
OOV_TOKEN = "<OOV>"
RANDOM_STATE = 42


def _ensure_nltk():
    """Tải stopwords nếu chưa có."""
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)


def clean_text(text: str) -> str:
    """Bước 1 — Làm sạch văn bản: lowercase, xóa HTML, ký tự đặc biệt, khoảng trắng thừa."""
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str, stop_words: set) -> list:
    """Bước 2 — Tách từ và loại bỏ stopwords."""
    tokens = text.split()
    return [t for t in tokens if t not in stop_words]


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Áp dụng cleaning + tokenize + encode label lên dataframe IMDB."""
    _ensure_nltk()
    stop_words = set(stopwords.words("english"))

    df = df.copy()
    df["clean_review"] = df["review"].astype(str).apply(clean_text)
    df["tokens"] = df["clean_review"].apply(lambda t: tokenize(t, stop_words))
    df["clean_review"] = df["tokens"].apply(lambda toks: " ".join(toks))
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})
    return df


def build_tokenizer(texts, vocab_size: int = VOCAB_SIZE, oov_token: str = OOV_TOKEN) -> Tokenizer:
    """Fit Tokenizer trên tập train."""
    tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
    tokenizer.fit_on_texts(texts)
    return tokenizer


def texts_to_padded(tokenizer: Tokenizer, texts, max_len: int = MAX_LEN):
    """Chuyển text thành sequence đã pad."""
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")


def split_data(X, y, val_size: float = 0.1, test_size: float = 0.1):
    """Chia 80% train / 10% val / 10% test."""
    # Tổng (val + test) = 0.2
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=val_size + test_size, random_state=RANDOM_STATE, stratify=y
    )
    # Chia đôi temp -> val / test
    rel = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel, random_state=RANDOM_STATE, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def full_pipeline(csv_path: str):
    """Chạy toàn bộ pipeline và trả về dữ liệu đã pad + tokenizer."""
    df = pd.read_csv(csv_path)
    df = preprocess_dataframe(df)

    X = df["clean_review"].values
    y = df["label"].values

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    tokenizer = build_tokenizer(X_train)
    X_train_pad = texts_to_padded(tokenizer, X_train)
    X_val_pad = texts_to_padded(tokenizer, X_val)
    X_test_pad = texts_to_padded(tokenizer, X_test)

    return {
        "tokenizer": tokenizer,
        "X_train": X_train_pad,
        "X_val": X_val_pad,
        "X_test": X_test_pad,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }
