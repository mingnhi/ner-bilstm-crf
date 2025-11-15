# src/evaluate.py

import os
import json
import numpy as np

from tensorflow.keras.models import load_model
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

from .config import MAX_SEQ_LEN, ID2LABEL, BATCH_SIZE
from .model import MockCRF, crf_loss, crf_accuracy  # QUAN TRỌNG: import custom layer + hàm loss/metric

# Chỉ dùng 1 file duy nhất
DATA_PATH = "data/train.conll"

# Model + vocab (đã lưu sau khi train)
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_ner.keras")
WORD2ID_PATH = os.path.join(MODEL_DIR, "word2id.json")

# Tỷ lệ tách test nội bộ (VD: 0.2 = 20% câu cuối làm test)
TEST_RATIO = 0.2


def load_model_and_vocab():
    """Load model (.keras) và word2id.json đã lưu khi train."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f" Không tìm thấy model: {MODEL_PATH}\n"
        )

    if not os.path.exists(WORD2ID_PATH):
        raise FileNotFoundError(
            f" Không tìm thấy file word2id: {WORD2ID_PATH}\n"
        )

    print(f" Đang load model từ: {MODEL_PATH}")
    # Quan trọng: KHAI BÁO custom_objects cho MockCRF + loss + metric
    model = load_model(
        MODEL_PATH,
        custom_objects={
            "MockCRF": MockCRF,
            "crf_loss": crf_loss,
            "crf_accuracy": crf_accuracy,
        },
    )

    print(f" Đang load word2id từ: {WORD2ID_PATH}")
    with open(WORD2ID_PATH, "r", encoding="utf-8") as f:
        word2id = json.load(f)

    return model, word2id


def read_conll_sentences(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f" Không tìm thấy file data: {path}")

    sentences_tokens = []
    sentences_labels = []

    cur_tokens = []
    cur_labels = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur_tokens:
                    sentences_tokens.append(cur_tokens)
                    sentences_labels.append(cur_labels)
                    cur_tokens = []
                    cur_labels = []
                continue

            parts = line.split()
            if len(parts) < 2:
                # dòng không hợp lệ, bỏ qua
                continue

            token = " ".join(parts[:-1])
            label = parts[-1]

            cur_tokens.append(token)
            cur_labels.append(label)

    if cur_tokens:
        sentences_tokens.append(cur_tokens)
        sentences_labels.append(cur_labels)

    print(f" Đọc được {len(sentences_tokens)} câu từ {path}")
    return sentences_tokens, sentences_labels


def encode_sentences(tokens_list, word2id, max_len):
    unk_id = word2id.get("<UNK>", 1)
    pad_id = word2id.get("<PAD>", 0)

    encoded = []

    for tokens in tokens_list:
        ids = [word2id.get(tok, unk_id) for tok in tokens]

        if len(ids) > max_len:
            ids = ids[:max_len]

        if len(ids) < max_len:
            ids = ids + [pad_id] * (max_len - len(ids))

        encoded.append(ids)

    return np.array(encoded, dtype=np.int32)


def encode_labels(labels_list, max_len):
    label2id = {label: idx for idx, label in ID2LABEL.items()}
    pad_label_id = label2id.get("O", 0)

    encoded = []

    for labels in labels_list:
        ids = [label2id.get(lab, pad_label_id) for lab in labels]

        if len(ids) > max_len:
            ids = ids[:max_len]

        if len(ids) < max_len:
            ids = ids + [pad_label_id] * (max_len - len(ids))

        encoded.append(ids)

    return np.array(encoded, dtype=np.int32)


def split_train_test(X_all, Y_all, test_ratio=0.2):
    num_sent = X_all.shape[0]
    num_test = max(1, int(num_sent * test_ratio))
    num_train = num_sent - num_test

    print(f" Tách dữ liệu nội bộ: {num_train} câu train (bỏ qua), {num_test} câu test để evaluate")

    X_test = X_all[num_train:]
    Y_test = Y_all[num_train:]
    return X_test, Y_test


def build_seqeval_inputs(X_test, Y_test, pred_ids, word2id):
    """
    Convert X, Y, pred_ids thành list-of-list label string cho seqeval.
    Bỏ qua token PAD (id == pad_id).
    """
    pad_id = word2id.get("<PAD>", 0)

    all_true = []
    all_pred = []

    num_sent, max_len = X_test.shape

    for i in range(num_sent):
        true_seq = []
        pred_seq = []

        for t in range(max_len):
            if int(X_test[i, t]) == pad_id:
                continue

            true_label_id = int(Y_test[i, t])
            pred_label_id = int(pred_ids[i, t])

            true_seq.append(ID2LABEL[true_label_id])
            pred_seq.append(ID2LABEL[pred_label_id])

        all_true.append(true_seq)
        all_pred.append(pred_seq)

    return all_true, all_pred


def main():
    # 1. Load model + vocab
    model, word2id = load_model_and_vocab()

    # 2. Đọc toàn bộ train.conll
    tokens_list, labels_list = read_conll_sentences(DATA_PATH)

    # 3. Encode theo vocab & label mapping đã train
    X_all = encode_sentences(tokens_list, word2id, MAX_SEQ_LEN)
    Y_all = encode_labels(labels_list, MAX_SEQ_LEN)

    print("X_all shape:", X_all.shape)
    print("Y_all shape:", Y_all.shape)

    # 4. Tách test nội bộ
    X_test, Y_test = split_train_test(X_all, Y_all, TEST_RATIO)

    # 5. Dự đoán trên test set
    print(" Đang dự đoán trên tập test nội bộ...")
    preds = model.predict(X_test, batch_size=BATCH_SIZE)
    pred_ids = np.argmax(preds, axis=-1)

    # 6. Chuẩn bị dữ liệu cho seqeval
    y_true, y_pred = build_seqeval_inputs(X_test, Y_test, pred_ids, word2id)

    # 7. Tính metrics
    print("\n===== BÁO CÁO ĐÁNH GIÁ NER (seqeval trên 20% test nội bộ) =====\n")
    print(classification_report(y_true, y_pred, digits=4))

    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("Tóm tắt:")
    print(f"  Precision: {p:.4f}")
    print(f"  Recall   : {r:.4f}")
    print(f"  F1-score : {f1:.4f}")
    print("\n Evaluate xong!")


if __name__ == "__main__":
    main()
