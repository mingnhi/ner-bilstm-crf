# src/data_utils.py

import numpy as np
from .config import (
    MAX_SEQ_LEN,
    VOCAB_SIZE,
    NUM_LABELS,
    NUM_TRAIN_SAMPLES,
    LABEL2ID,
)
from tensorflow.keras.utils import pad_sequences


def create_dummy_data():
    """
    Tạo dữ liệu giả để test mô hình.
    X: (num_samples, max_seq_len) với giá trị từ 1..VOCAB_SIZE-1
    Y: (num_samples, max_seq_len) với giá trị từ 0..NUM_LABELS-1 (ID của nhãn)
    """

    X_train = np.random.randint(
        low=1,
        high=VOCAB_SIZE,
        size=(NUM_TRAIN_SAMPLES, MAX_SEQ_LEN),
        dtype=np.int32,
    )

    Y_train = np.random.randint(
        low=0,
        high=NUM_LABELS,
        size=(NUM_TRAIN_SAMPLES, MAX_SEQ_LEN),
        dtype=np.int32,
    )

    return X_train, Y_train


# ===========================
#  Hàm load dataset NER thật
# ===========================

def load_conll_data(
    filepath: str,
    max_len: int = MAX_SEQ_LEN,
    max_sentences: int | None = None,
):
    """
    Đọc file NER dạng CoNLL (token + label mỗi dòng, câu cách nhau dòng trống).
    Trả về:
        X_padded: (num_sentences, max_len)
        Y_padded: (num_sentences, max_len)
        word2id: dict mapping token -> id
    """

    sentences_tokens: list[list[str]] = []
    sentences_labels: list[list[str]] = []

    tokens: list[str] = []
    labels: list[str] = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Dòng trống => kết thúc 1 câu
            if not line:
                if tokens:
                    sentences_tokens.append(tokens)
                    sentences_labels.append(labels)
                    tokens, labels = [], []

                    if max_sentences is not None and len(sentences_tokens) >= max_sentences:
                        break
                continue

            # Ví dụ bỏ qua dòng -DOCSTART- nếu có
            if line.startswith("-DOCSTART-"):
                continue

            parts = line.split()
            # Giả sử format: token ... label (label ở cột cuối)
            token = parts[0]
            tag = parts[-1]

            tokens.append(token)
            labels.append(tag)

    # Nếu file không kết thúc bằng dòng trống
    if tokens:
        sentences_tokens.append(tokens)
        sentences_labels.append(labels)

    print(f"👉 Đọc được {len(sentences_tokens)} câu từ {filepath}")

    # ========= Build vocab =========
    # 0: <PAD>, 1: <UNK>, token thật bắt đầu từ 2
    word2id: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    next_id = 2

    for sent in sentences_tokens:
        for token in sent:
            if token not in word2id:
                word2id[token] = next_id
                next_id += 1

    # ========= Encode tokens & labels =========
    encoded_X: list[list[int]] = []
    encoded_Y: list[list[int]] = []

    for sent_tokens, sent_labels in zip(sentences_tokens, sentences_labels):
        x_ids = [
            word2id.get(tok, word2id["<UNK>"])
            for tok in sent_tokens
        ]
        y_ids = [
            LABEL2ID.get(tag, LABEL2ID["O"])  # tag lạ → gán "O"
            for tag in sent_labels
        ]
        encoded_X.append(x_ids)
        encoded_Y.append(y_ids)

    # ========= Padding =========
    X_padded = pad_sequences(
        encoded_X,
        maxlen=max_len,
        padding="post",
        truncating="post",
        value=word2id["<PAD>"],   # id cho padding token
    )

    Y_padded = pad_sequences(
        encoded_Y,
        maxlen=max_len,
        padding="post",
        truncating="post",
        value=LABEL2ID["O"],      # padding label = "O"
    )

    X_padded = np.array(X_padded, dtype=np.int32)
    Y_padded = np.array(Y_padded, dtype=np.int32)

    print("X_padded shape:", X_padded.shape)
    print("Y_padded shape:", Y_padded.shape)
    print("Vocab size (len(word2id)):", len(word2id))

    return X_padded, Y_padded, word2id
