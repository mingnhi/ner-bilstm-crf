# src/api.py

import os
import json
from typing import List

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from tensorflow.keras.models import load_model

from .config import MAX_SEQ_LEN, ID2LABEL
from .model import MockCRF, crf_loss, crf_accuracy


# ==== PATHS ====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_ner.keras")
WORD2ID_PATH = os.path.join(MODEL_DIR, "word2id.json")


# ==== FASTAPI APP ====
app = FastAPI(
    title="Vietnamese NER API",
    description="BiLSTM-(Mock)CRF cho NER tiếng Việt",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====== Schemas ======

class NERRequest(BaseModel):
    text: str


class EntityToken(BaseModel):
    token: str
    label: str


class NERResponse(BaseModel):
    tokens: List[EntityToken]


# ====== Load model on startup ======
model = None
word2id = None


@app.on_event("startup")
def load_resources():
    global model, word2id

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy model: {MODEL_PATH}. Hãy train trước bằng: python -m src.train"
        )

    if not os.path.exists(WORD2ID_PATH):
        raise FileNotFoundError(
            f"Không có file vocab: {WORD2ID_PATH}"
        )

    print(f"[API] Đang load model từ {MODEL_PATH}...")
    model = load_model(
        MODEL_PATH,
        custom_objects={
            "MockCRF": MockCRF,
            "crf_loss": crf_loss,
            "crf_accuracy": crf_accuracy,
        },
    )

    print(f"[API] Đang load word2id từ {WORD2ID_PATH}...")
    with open(WORD2ID_PATH, "r", encoding="utf-8") as f:
        word2id = json.load(f)

    print("[API] Model + vocab đã sẵn sàng!")


# ====== Utils ======

def simple_tokenize(text: str):
    return text.strip().split()


def encode_sentence(tokens, max_len, word2id):
    unk_id = word2id.get("<UNK>", 1)
    pad_id = word2id.get("<PAD>", 0)
    ids = [word2id.get(tok, unk_id) for tok in tokens]

    if len(ids) > max_len:
        ids = ids[:max_len]
    if len(ids) < max_len:
        ids += [pad_id] * (max_len - len(ids))

    return np.array([ids], dtype=np.int32)


# ====== UI ======

@app.get("/", response_class=HTMLResponse)
def ui_home():
    """Giao diện web cho demo NER (UI nâng cấp)."""
    return """
    <!DOCTYPE html>
    <html lang="vi">
    <head>
        <meta charset="UTF-8">
        <title>Vietnamese NER Demo</title>
        <style>
            :root {
                --bg: #0f172a;
                --card-bg: #020617;
                --accent: #22c55e;
                --accent-soft: rgba(34, 197, 94, 0.15);
                --border-soft: rgba(148, 163, 184, 0.3);
                --text-main: #e5e7eb;
                --text-sub: #9ca3af;
                --input-bg: #020617;
            }
            * {
                box-sizing: border-box;
            }
            body {
                font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                background: radial-gradient(circle at top, #1e293b 0, #020617 55%);
                color: var(--text-main);
                margin: 0;
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 24px;
            }
            .container {
                width: 100%;
                max-width: 960px;
                background: linear-gradient(145deg, #020617, #020617);
                border-radius: 20px;
                border: 1px solid rgba(148, 163, 184, 0.35);
                box-shadow:
                    0 18px 45px rgba(15, 23, 42, 0.9),
                    0 0 0 1px rgba(15, 23, 42, 0.8);
                padding: 24px 26px 26px;
                position: relative;
                overflow: hidden;
            }
            .glow {
                position: absolute;
                inset: -40px;
                background:
                  radial-gradient(circle at top left, rgba(56,189,248,0.12), transparent 55%),
                  radial-gradient(circle at top right, rgba(94,234,212,0.12), transparent 55%);
                pointer-events: none;
                z-index: -1;
            }
            .header-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 16px;
                margin-bottom: 18px;
            }
            h1 {
                font-size: 24px;
                font-weight: 650;
                letter-spacing: 0.03em;
                display: flex;
                align-items: center;
                gap: 10px;
                margin: 0;
            }
            h1 span.logo-dot {
                width: 9px;
                height: 9px;
                border-radius: 999px;
                background: linear-gradient(135deg, #22c55e, #2dd4bf);
                box-shadow: 0 0 12px rgba(34,197,94,0.7);
            }
            .subtitle {
                margin: 0;
                font-size: 13px;
                color: var(--text-sub);
            }
            .pill {
                padding: 4px 10px;
                border-radius: 999px;
                border: 1px solid rgba(148, 163, 184, 0.35);
                font-size: 11px;
                color: var(--text-sub);
                display: inline-flex;
                align-items: center;
                gap: 6px;
                background: rgba(15, 23, 42, 0.8);
            }
            .pill-dot {
                width: 6px;
                height: 6px;
                border-radius: 999px;
                background: #22c55e;
            }

            .input-card {
                margin-top: 8px;
                border-radius: 16px;
                border: 1px solid var(--border-soft);
                padding: 14px 14px 12px;
                background: radial-gradient(circle at top left, rgba(51,65,85,0.35), rgba(15,23,42,0.9));
            }
            label {
                font-size: 13px;
                color: var(--text-sub);
                display: block;
                margin-bottom: 6px;
            }
            .example-text {
                font-size: 12px;
                color: var(--text-sub);
                margin-top: 4px;
            }
            textarea {
                width: 100%;
                min-height: 70px;
                max-height: 200px;
                resize: vertical;
                border-radius: 12px;
                border: 1px solid rgba(148, 163, 184, 0.45);
                padding: 10px 11px;
                font-size: 14px;
                font-family: inherit;
                background: rgba(15, 23, 42, 0.85);
                color: var(--text-main);
                outline: none;
                box-shadow: inset 0 0 0 1px rgba(15,23,42,0.75);
            }
            textarea:focus {
                border-color: rgba(56, 189, 248, 0.9);
                box-shadow:
                    0 0 0 1px rgba(56, 189, 248, 0.5),
                    0 0 35px rgba(56,189,248,0.25);
            }

            .actions-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-top: 10px;
                gap: 10px;
            }
            button {
                padding: 9px 18px;
                font-size: 14px;
                border-radius: 999px;
                border: none;
                outline: none;
                cursor: pointer;
                display: inline-flex;
                align-items: center;
                gap: 8px;
                background: radial-gradient(circle at top, #22c55e, #16a34a);
                color: #0b1120;
                font-weight: 600;
                letter-spacing: 0.03em;
                box-shadow:
                    0 12px 30px rgba(34,197,94,0.55),
                    0 0 0 1px rgba(21,128,61,0.8);
                transition: all 0.14s ease-out;
            }
            button:hover {
                transform: translateY(-1px);
                box-shadow:
                    0 16px 36px rgba(34,197,94,0.7),
                    0 0 0 1px rgba(34,197,94,0.9);
            }
            button:active {
                transform: translateY(0);
                box-shadow:
                    0 6px 16px rgba(22,163,74,0.6),
                    0 0 0 1px rgba(21,128,61,0.9);
            }
            .btn-secondary {
                background: transparent;
                color: var(--text-sub);
                border: 1px solid rgba(148,163,184,0.7);
                box-shadow: none;
                font-weight: 500;
            }
            .btn-secondary:hover {
                border-color: rgba(148,163,184,1);
                background: rgba(15,23,42,0.85);
                transform: none;
                box-shadow: 0 0 0 1px rgba(15,23,42,0.8);
            }

            .legend {
                font-size: 11px;
                color: var(--text-sub);
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
                align-items: center;
            }
            .legend span {
                display: inline-flex;
                align-items: center;
                gap: 5px;
                padding: 2px 8px;
                border-radius: 999px;
                background: rgba(15,23,42,0.7);
                border: 1px solid rgba(148,163,184,0.5);
            }
            .dot-per { width: 8px; height: 8px; border-radius: 999px; background: #f97316; }
            .dot-org { width: 8px; height: 8px; border-radius: 999px; background: #3b82f6; }
            .dot-loc { width: 8px; height: 8px; border-radius: 999px; background: #22c55e; }
            .dot-misc { width: 8px; height: 8px; border-radius: 999px; background: #eab308; }

            .result-card {
                margin-top: 18px;
                border-radius: 16px;
                border: 1px solid var(--border-soft);
                padding: 10px 12px 12px;
                background: radial-gradient(circle at top, rgba(15,23,42,1), rgba(15,23,42,0.96));
            }
            .result-title {
                font-size: 13px;
                color: var(--text-sub);
                margin-bottom: 8px;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .tokens-line {
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
            }
            .token-chip {
                padding: 4px 7px 3px;
                border-radius: 999px;
                font-size: 13px;
                display: inline-flex;
                align-items: baseline;
                gap: 4px;
                background: rgba(15,23,42,0.9);
                border: 1px solid rgba(51,65,85,0.9);
            }
            .label-pill {
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                padding: 1px 6px 1px;
                border-radius: 999px;
                font-weight: 600;
                border: 1px solid;
            }
            .label-per {
                background: rgba(249,115,22,0.12);
                border-color: rgba(249,115,22,0.7);
                color: #fed7aa;
            }
            .label-org {
                background: rgba(59,130,246,0.15);
                border-color: rgba(59,130,246,0.9);
                color: #bfdbfe;
            }
            .label-loc {
                background: rgba(34,197,94,0.18);
                border-color: rgba(34,197,94,0.9);
                color: #bbf7d0;
            }
            .label-misc {
                background: rgba(234,179,8,0.18);
                border-color: rgba(234,179,8,0.9);
                color: #fef9c3;
            }
            .token-text {
                color: var(--text-main);
            }
            .o-label {
                font-size: 11px;
                color: rgba(148,163,184,0.7);
            }

            .error-msg {
                margin-top: 10px;
                font-size: 12px;
                color: #fecaca;
            }
            .loading {
                font-size: 12px;
                color: #a5b4fc;
            }

            @media (max-width: 640px) {
                .container {
                    padding: 18px 16px 18px;
                }
                h1 {
                    font-size: 20px;
                }
                .header-row {
                    flex-direction: column;
                    align-items: flex-start;
                }
            }
        </style>
    </head>
    <body>
        <div class="glow"></div>
        <div class="container">
            <div class="header-row">
                <div>
                    <h1><span class="logo-dot"></span>Vietnamese NER Demo</h1>
                    <p class="subtitle">BiLSTM + CRF (mock) · Nhận diện thực thể tiếng Việt (PER, ORG, LOC, MISC)</p>
                </div>
                <div class="pill">
                    <span class="pill-dot"></span>
                    <span>Model: bilstm_ner.keras</span>
                </div>
            </div>

            <div class="input-card">
                <label for="text">Nhập câu tiếng Việt:</label>
                <textarea id="text" placeholder="Ví dụ: Hà My Linh đăng quang Hoa hậu Việt Nam 2023 ."></textarea>
                <div class="actions-row">
                    <div class="legend">
                        <span><span class="dot-per"></span>PER (Người)</span>
                        <span><span class="dot-org"></span>ORG (Tổ chức)</span>
                        <span><span class="dot-loc"></span>LOC (Địa danh)</span>
                        <span><span class="dot-misc"></span>MISC (Khác)</span>
                    </div>
                    <div style="display:flex; gap:8px;">
                        <button class="btn-secondary" onclick="fillExample()">Ví dụ</button>
                        <button onclick="predictNER()" id="btnPredict">
                            <span> Dự đoán NER</span>
                        </button>
                    </div>
                </div>
                <p class="example-text">
                    Gợi ý: “Minh đến thăm Công ty FPT Software ở Hà Nội .” hoặc “Hà My Linh đăng quang Hoa hậu Việt Nam 2023 .”
                </p>
            </div>

            <div id="status" class="loading"></div>
            <div id="result" class="result-card" style="display:none;"></div>
        </div>

        <script>
            function mapLabelClass(label) {
                if (label === "O") return "o-label";
                if (label.endsWith("PER")) return "label-per";
                if (label.endsWith("ORG")) return "label-org";
                if (label.endsWith("LOC")) return "label-loc";
                if (label.endsWith("MISC")) return "label-misc";
                return "o-label";
            }

            function fillExample() {
                const textarea = document.getElementById("text");
                textarea.value = "Hà My Linh đăng quang Hoa hậu Việt Nam 2023 .";
                textarea.focus();
            }

            async function predictNER() {
                const textEl = document.getElementById("text");
                const statusEl = document.getElementById("status");
                const resultEl = document.getElementById("result");
                const btn = document.getElementById("btnPredict");
                const text = textEl.value.trim();

                if (!text) {
                    alert("Hãy nhập yêu cầu ");
                    return;
                }

                statusEl.textContent = " Đang gửi lên model NER...";
                resultEl.style.display = "none";
                resultEl.innerHTML = "";
                btn.disabled = true;
                btn.style.opacity = 0.7;

                try {
                    const res = await fetch("/predict", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ text })
                    });

                    if (!res.ok) {
                        throw new Error("HTTP " + res.status);
                    }

                    const data = await res.json();
                    statusEl.textContent = "";

                    let html = '<div class="result-title">' +
                               '<span>Kết quả NER</span>' +
                               '<span style="font-size:11px; color:#9ca3af;">' +
                               data.tokens.length + ' token</span></div>';

                    html += '<div class="tokens-line">';

                    data.tokens.forEach(item => {
                        if (item.label === "O") {
                            html += `
                                <span class="token-chip">
                                    <span class="token-text">${item.token}</span>
                                    <span class="o-label">O</span>
                                </span>
                            `;
                        } else {
                            const cls = mapLabelClass(item.label);
                            html += `
                                <span class="token-chip">
                                    <span class="token-text">${item.token}</span>
                                    <span class="label-pill ${cls}">${item.label}</span>
                                </span>
                            `;
                        }
                    });

                    html += "</div>";
                    resultEl.innerHTML = html;
                    resultEl.style.display = "block";
                } catch (err) {
                    console.error(err);
                    statusEl.innerHTML = '<span class="error-msg"> Lỗi gọi API /predict. Kiểm tra console & server nhé.</span>';
                } finally {
                    btn.disabled = false;
                    btn.style.opacity = 1;
                }
            }
        </script>
    </body>
    </html>
    """


# ====== API ======

@app.post("/predict", response_model=NERResponse)
def predict_ner(req: NERRequest):

    tokens = simple_tokenize(req.text)
    x = encode_sentence(tokens, MAX_SEQ_LEN, word2id)

    preds = model.predict(x)
    pred_ids = np.argmax(preds, axis=-1)[0]

    output = []
    for tok, lid in zip(tokens, pred_ids[: len(tokens)]):
        output.append(EntityToken(token=tok, label=ID2LABEL[int(lid)]))

    return NERResponse(tokens=output)
