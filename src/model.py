# src/model.py

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    TimeDistributed,
)
from tensorflow.keras.optimizers import Adam

class MockCRF(tf.keras.layers.Layer):
    """Mô phỏng lớp CRF để minh họa kiến trúc."""
    def __init__(self, num_labels, **kwargs):
        super().__init__(**kwargs)
        self.num_labels = num_labels
    
    def call(self, inputs, mask=None):
        # Trong thực tế, lớp CRF sẽ tính toán Viterbi path.
        return inputs # Trả về logits (scores)

def crf_loss(y_true, y_pred):
    # Trong thực tế, đây là hàm loss của CRF (negative log likelihood)
    return tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred) 

def crf_accuracy(y_true, y_pred):
    # Trong thực tế, đây là hàm accuracy của CRF
    return tf.keras.metrics.sparse_categorical_accuracy(y_true, y_pred)
# --- Kết thúc Placeholder ---
CRF = MockCRF

def build_bilstm_crf_model(
    max_len: int,
    vocab_size: int,
    embedding_dim: int,
    lstm_units: int,
    num_labels: int,
    learning_rate: float,
):
  
    # Kiến trúc Bi-LSTM + CRF:
    # 1. Input
    # 2. Embedding
    # 3. Bi-LSTM
    # 4. TimeDistributed Dense (tạo logits)
    # 5. CRF Layer
   
    # 1. Input: (batch_size, max_len)
    input_layer = Input(shape=(max_len,), name="word_input")

    # 2. Embedding: (batch_size, max_len, embedding_dim)
    embedding_layer = Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        input_length=max_len,
        mask_zero=True,  # bỏ qua padding (id = 0)
        name="word_embedding",
    )(input_layer)

    # 3. Bi-LSTM: (batch_size, max_len, 2 * lstm_units)
    bilstm_layer = Bidirectional(
        LSTM(
            lstm_units,
            return_sequences=True,
            dropout=0.1,
            recurrent_dropout=0.1,
            name="bilstm",
        )
    )(embedding_layer)

    # 4. TimeDistributed Dense + Softmax: dự đoán nhãn cho từng token
    #    Output: (batch_size, max_len, num_labels)
    logits = TimeDistributed(
        Dense(num_labels, activation="softmax"),
        name="time_distributed_dense",
    )(bilstm_layer)
    
    crf_layer = CRF(num_labels, name="crf_layer")
    output_layer = crf_layer(logits) # Đầu ra của CRF là chuỗi nhãn tối ưu

    # 5. Build model
    model = Model(inputs=input_layer, outputs=output_layer, name="BiLSTM_CRF_NER")

    # Dùng sparse_categorical_crossentropy vì Y_train là ID nhãn (không one-hot)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=crf_loss,
        metrics=[crf_accuracy],
    )

    return model
