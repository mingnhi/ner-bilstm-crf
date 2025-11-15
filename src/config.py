MAX_SEQ_LEN = 50          # Độ dài tối đa câu (sau padding)
VOCAB_SIZE = 10000        # Số lượng từ trong vocab
LABELS = [
    "O",        # 0
    "B-PER",    # 1
    "I-PER",    # 2
    "B-ORG",    # 3
    "I-ORG",    # 4
    "B-LOC",    # 5
    "I-LOC",    # 6
    "B-MISC",   # 7
    "I-MISC",   # 8
]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}
NUM_LABELS = len(LABELS)   # = 9
EMBEDDING_DIM = 100       # Kích thước embedding
LSTM_UNITS = 128          # Số units LSTM mỗi chiều
LEARNING_RATE = 0.001

# Dữ liệu demo
NUM_TRAIN_SAMPLES = 1000  # Số câu train giả lập
BATCH_SIZE = 4
EPOCHS = 30
