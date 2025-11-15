# src/train.py
import numpy as np
import os
import json
from .config import (
    MAX_SEQ_LEN,
    VOCAB_SIZE,
    EMBEDDING_DIM,
    LSTM_UNITS,
    NUM_LABELS,
    LEARNING_RATE,
    BATCH_SIZE,
    EPOCHS,
    ID2LABEL,
)
from .model import build_bilstm_crf_model
from .data_utils import create_dummy_data, load_conll_data

USE_DUMMY = False
REAL_DATA_PATH = "data/train.conll"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_ner.keras")
WORD2ID_PATH = os.path.join(MODEL_DIR, "word2id.json")


def main():
    # 1. Load / tạo dữ liệu
    if USE_DUMMY:
        print(" Dùng dữ liệu giả (dummy) để train...")
        X_train, Y_train = create_dummy_data()
        vocab_size = VOCAB_SIZE
        word2id = None
    else:
        print(f"Load dataset NER thật từ: {REAL_DATA_PATH}")
        X_train, Y_train, word2id = load_conll_data(REAL_DATA_PATH)
        vocab_size = len(word2id)
        print(f" Đọc được {X_train.shape[0]} câu từ {REAL_DATA_PATH}")
        print("X_padded shape:", X_train.shape)
        print("Y_padded shape:", Y_train.shape)
        print("Vocab size (len(word2id)):", vocab_size)

    print("X_train shape:", X_train.shape)
    print("Y_train shape:", Y_train.shape)
    print("Vocab size dùng cho Embedding:", vocab_size)


    # 2. Build model
    print("Xây dựng mô hình Bi-LSTM-CRF...")
    model = build_bilstm_crf_model(
        max_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        lstm_units=LSTM_UNITS,
        num_labels=NUM_LABELS,
        learning_rate=LEARNING_RATE,
    )

    model.summary()

    # 3. Train
    print(" Bắt đầu huấn luyện...")
    history = model.fit(
        X_train,
        Y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.1,
        verbose=1,
    )

    print("Train xong!")
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    model.save(MODEL_PATH)
    print(f" Đã lưu model vào: {MODEL_PATH}")
    if word2id is not None:
        with open(WORD2ID_PATH, "w", encoding="utf-8") as f:
            json.dump(word2id, f, ensure_ascii=False, indent=2)
        print(f" Đã lưu word2id vào: {WORD2ID_PATH}")
    else:
        print("Không có word2id (đang dùng dummy data), nên không lưu word2id.json")
    # 4. Test predict trên câu đầu tiên trong tập train
    

    idx = 0  # câu thứ mấy trong tập train, có thể đổi số này
    sample = X_train[idx : idx + 1]  # shape (1, MAX_SEQ_LEN)
    true_ids = Y_train[idx]          # shape (MAX_SEQ_LEN,)

    pred = model.predict(sample)
    print("Dự đoán shape:", pred.shape)

    # Lấy ID nhãn dự đoán bằng argmax
    pred_ids = np.argmax(pred, axis=-1)[0]  # (MAX_SEQ_LEN,)

    print("True label IDs  :", true_ids)
    print("Pred label IDs  :", pred_ids)

    # Map sang nhãn dạng text
    true_labels = [ID2LABEL[i] for i in true_ids]
    pred_labels = [ID2LABEL[i] for i in pred_ids]

    print("True labels:", true_labels)
    print("Pred labels:", pred_labels)

    # Nếu có word2id thì in luôn token (ngon hơn)
    print(f"\n===== BẢNG SO SÁNH TOKEN / GOLD / PRED (câu {idx}) =====")
    print(f"{'Token':15s} {'Gold':10s} {'Pred'}")
    print("-" * 40)

    # Nếu có word2id, xây id2word; nếu không thì in id thôi
    id2word = None
    if word2id is not None:
        id2word = {v: k for k, v in word2id.items()}

    for pos in range(MAX_SEQ_LEN):
        tok_id = int(sample[0][pos])
        gold = true_labels[pos]
        pred_lab = pred_labels[pos]

        if id2word is not None:
            token = id2word.get(tok_id, "<UNK_ID>")
        else:
            token = str(tok_id)

        print(f"{token:15s} {gold:10s} {pred_lab}")


if __name__ == "__main__":
    main()
