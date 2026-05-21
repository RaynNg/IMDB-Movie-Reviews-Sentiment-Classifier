"""
Định nghĩa kiến trúc LSTM cho bài toán phân loại cảm xúc (binary).
Mô hình gồm 9 layers (>= 7 theo yêu cầu đề bài).
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Embedding,
    LSTM,
    Dense,
    Dropout,
    Bidirectional,
)
from tensorflow.keras.optimizers import Adam

VOCAB_SIZE = 10000
MAX_LEN = 200
EMBED_DIM = 128


def build_lstm_model(
    vocab_size: int = VOCAB_SIZE,
    max_len: int = MAX_LEN,
    embed_dim: int = EMBED_DIM,
) -> Sequential:
    """Xây dựng mô hình LSTM 9 layers."""
    model = Sequential([
        # 1. Input — shape cố định cho Keras 3
        Input(shape=(max_len,), dtype="int32"),
        # 2. Embedding
        Embedding(input_dim=vocab_size, output_dim=embed_dim),
        # 3. BiLSTM — đủ mạnh, không cần chồng 3 lớp
        Bidirectional(LSTM(64)),
        # 4. Dropout mạnh hơn để chống overfit
        Dropout(0.5),
        # 5. Dense ẩn
        Dense(64, activation="relu"),
        # 6. Dropout
        Dropout(0.5),
        # 7. Dense ẩn 2 (để đủ >=7 layers theo yêu cầu đề bài)
        Dense(32, activation="relu"),
        # 8. Dropout cuối
        Dropout(0.3),
        # 9. Output
        Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
