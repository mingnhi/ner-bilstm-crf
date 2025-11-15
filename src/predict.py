# src/predict.py

import os
import sys
import json
import numpy as np

from tensorflow.keras.models import load_model

from .config import MAX_SEQ_LEN, ID2LABEL

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_ner.keras")  # 🔥 .keras
WORD2ID_PATH = os.path.join(MODEL_DIR, "word2id.json")


def load_resources():
    """Load model và word2id từ thư mục models/"""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy model: {MODEL_PATH}.\n"
            "Bro hãy chạy: python -m src.train để train và lưu model trước nhé."
        )

    if not os.path.exists(WORD2ID_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy file word2id: {WORD2ID_PATH}.\n"
            "Bro hãy đảm bảo train.py đã lưu word2id.json (dùng real data, không phải dummy)."
        )

    print(f" Đang load model từ: {MODEL_PATH}")
    # Native Keras format → không dùng legacy H5 loader nữa
    model = load_model(MODEL_PATH)

    print(f" Đang load word2id từ: {WORD2ID_PATH}")
    with open(WORD2ID_PATH, "r", encoding="utf-8") as f:
        word2id = json.load(f)

    return model, word2id


def tokenize(text: str):
    """
    Tokenize đơn giản: tách theo dấu cách.
    Sau này nếu dùng tokenizer xịn (VD: Underthesea, VnCoreNLP)
    thì chỉ cần sửa hàm này.
    """
    text = text.strip()
    if not text:
        return []
    tokens = text.split()
    return tokens


def encode_sentence(tokens, word2id, max_len: int):
    """
    Map token -> id, sau đó pad / truncate về max_len.
    Giả định:
      - 0 là PAD
      - nếu có <UNK> trong word2id thì dùng nó cho từ lạ
    """
    unk_id = word2id.get("<UNK>", 1)  # nếu không có thì default = 1
    pad_id = word2id.get("<PAD>", 0)  # nếu không có thì default = 0

    ids = []
    for tok in tokens:
        tok_id = word2id.get(tok, unk_id)
        ids.append(tok_id)

    # truncate
    if len(ids) > max_len:
        ids = ids[:max_len]

    # pad
    if len(ids) < max_len:
        ids = ids + [pad_id] * (max_len - len(ids))

    arr = np.array(ids, dtype=np.int32)[None, :]  # shape (1, max_len)
    return arr


def predict_sentence(text: str):
    model, word2id = load_resources()

    tokens = tokenize(text)
    if not tokens:
        print("❌ Câu rỗng, không có gì để dự đoán.")
        return

    encoded = encode_sentence(tokens, word2id, MAX_SEQ_LEN)

    # Dự đoán
    preds = model.predict(encoded)
    pred_ids = np.argmax(preds, axis=-1)[0]  # (MAX_SEQ_LEN,)

    # Chỉ lấy phần tương ứng số token thật (không in PAD)
    pred_ids = pred_ids[: len(tokens)]

    pred_labels = [ID2LABEL[i] for i in pred_ids]

    print("\n===== KẾT QUẢ NER =====")
    print(f"{'Token':15s} {'Label'}")
    print("-" * 30)
    for tok, lab in zip(tokens, pred_labels):
        print(f"{tok:15s} {lab}")

    print("\n Xong!")


def main():
    # Nếu user truyền câu ngay trên command line:
    # python -m src.predict "Minh đến thăm Công ty FPT Software ở Hà Nội ."
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = input("Nhập câu tiếng Việt để dự đoán NER:\n> ")

    predict_sentence(text)


if __name__ == "__main__":
    main()
