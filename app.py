"""
Interactive Streamlit Application + Documentation-Based RAG Chatbot
Project: Option 2 — Multilingual Neural Dialogue Generation (Arabic & English)
Covers Bonus Sections 5.1 (Interactive App) & 5.2 (RAG Chatbot).

Run with:
    streamlit run app.py
"""

import re
import time
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Page Config & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multilingual Dialogue Generation (AR/EN)",
    page_icon="💬",
    layout="wide",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARTIFACTS_DIR = Path("artifacts")
DOC_PATH = Path("DOCUMENTATION.md")
MAX_LEN = 64
MAX_GEN_LEN = 40
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def detect_language(text: str) -> str:
    """Detect Arabic vs. English based on Unicode Arabic character presence."""
    return "ar" if ARABIC_RE.search(str(text)) else "en"


# ---------------------------------------------------------------------------
# Model 1 Architecture (Traditional Seq2Seq LSTM)
# ---------------------------------------------------------------------------
class LSTMEncoder(nn.Module):
    def __init__(self, input_size, emb_size, hid_size, n_layers=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Embedding(input_size, emb_size, padding_idx=pad_idx)
        self.rnn = nn.LSTM(
            emb_size, hid_size, num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0, batch_first=True
        )

    def forward(self, src):
        _, (hidden, cell) = self.rnn(self.dropout(self.embedding(src)))
        return hidden, cell


class LSTMDecoder(nn.Module):
    def __init__(self, output_size, emb_size, hid_size, n_layers=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Embedding(output_size, emb_size, padding_idx=pad_idx)
        self.rnn = nn.LSTM(
            emb_size, hid_size, num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0, batch_first=True
        )
        self.fc_out = nn.Linear(hid_size, output_size)

    def forward(self, inp, hidden, cell):
        outputs, (hidden, cell) = self.rnn(
            self.dropout(self.embedding(inp.unsqueeze(1))), (hidden, cell)
        )
        return self.fc_out(outputs.squeeze(1)), hidden, cell


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder


# ---------------------------------------------------------------------------
# Model 2 Architecture (Transformer From Scratch — No nn.Transformer*)
# ---------------------------------------------------------------------------
class InputEmbedding(nn.Module):
    def __init__(self, d_model, vocab_size, pad_idx=0):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_seq_len, d_model)
        pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        B, q_len, k_len, v_len = q.size(0), q.size(1), k.size(1), v.size(1)
        Q = self.W_Q(q).view(B, q_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(k).view(B, k_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(v).view(B, v_len, self.num_heads, self.d_k).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        x = (weights @ V).transpose(1, 2).contiguous().view(B, q_len, self.d_model)
        return self.W_O(x)


class ResidualConnection(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.layer_norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sub_out):
        return self.layer_norm(x + self.dropout(sub_out))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.res1 = ResidualConnection(d_model, dropout)
        self.res2 = ResidualConnection(d_model, dropout)

    def forward(self, x, src_mask):
        x = self.res1(x, self.self_attn(x, x, x, src_mask))
        return self.res2(x, self.feed_forward(x))


class Encoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = LayerNorm(d_model)

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.res1 = ResidualConnection(d_model, dropout)
        self.res2 = ResidualConnection(d_model, dropout)
        self.res3 = ResidualConnection(d_model, dropout)

    def forward(self, x, enc_out, src_mask, trg_mask):
        x = self.res1(x, self.self_attn(x, x, x, trg_mask))
        x = self.res2(x, self.cross_attn(x, enc_out, enc_out, src_mask))
        return self.res3(x, self.feed_forward(x))


class Decoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = LayerNorm(d_model)

    def forward(self, x, enc_out, src_mask, trg_mask):
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, trg_mask)
        return self.norm(x)


class ProjectionLayer(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return self.proj(x)


def make_src_mask(src, pad_idx=0):
    return (src != pad_idx).unsqueeze(1).unsqueeze(2)


def make_trg_mask(trg, pad_idx=0):
    pad_mask = (trg != pad_idx).unsqueeze(1).unsqueeze(2)
    causal_mask = torch.tril(
        torch.ones((trg.size(1), trg.size(1)), device=trg.device, dtype=torch.bool)
    ).unsqueeze(0).unsqueeze(0)
    return pad_mask & causal_mask


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_seq_len, dropout, pad_idx):
        super().__init__()
        self.src_embed = InputEmbedding(d_model, vocab_size, pad_idx)
        self.trg_embed = InputEmbedding(d_model, vocab_size, pad_idx)
        self.src_pos = PositionalEncoding(d_model, max_seq_len, dropout)
        self.trg_pos = PositionalEncoding(d_model, max_seq_len, dropout)
        self.encoder = Encoder(num_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_layers, d_model, num_heads, d_ff, dropout)
        self.projection = ProjectionLayer(d_model, vocab_size)

    def encode(self, src, src_mask):
        return self.encoder(self.src_pos(self.src_embed(src)), src_mask)

    def decode(self, trg, enc_out, src_mask, trg_mask):
        return self.decoder(self.trg_pos(self.trg_embed(trg)), enc_out, src_mask, trg_mask)


# ---------------------------------------------------------------------------
# Cached Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading BPE tokenizer & Model 1 / Model 2...")
def load_bpe_and_scratch_models():
    bpe_tok = Tokenizer.from_file(str(ARTIFACTS_DIR / "bpe_tokenizer.json"))
    pad_idx = bpe_tok.token_to_id("<pad>")
    sos_idx = bpe_tok.token_to_id("<sos>")
    eos_idx = bpe_tok.token_to_id("<eos>")

    # Model 1
    ckpt1 = torch.load(ARTIFACTS_DIR / "model1_seq2seq_lstm_best.pt", map_location=DEVICE)
    c1 = ckpt1["config"]
    m1 = Seq2Seq(
        LSTMEncoder(c1["vocab_size"], c1["emb_dim"], c1["hidden_size"], c1["num_layers"], c1["dropout"], pad_idx),
        LSTMDecoder(c1["vocab_size"], c1["emb_dim"], c1["hidden_size"], c1["num_layers"], c1["dropout"], pad_idx),
    ).to(DEVICE)
    m1.load_state_dict(ckpt1["model_state_dict"])
    m1.eval()

    # Model 2
    ckpt2 = torch.load(ARTIFACTS_DIR / "model2_transformer_scratch_best.pt", map_location=DEVICE)
    m2 = Transformer(**ckpt2["config"]).to(DEVICE)
    m2.load_state_dict(ckpt2["model_state_dict"])
    m2.eval()

    return bpe_tok, pad_idx, sos_idx, eos_idx, m1, m2


@st.cache_resource(show_spinner="Loading pretrained mT5-small + LoRA (Model 3)...")
def load_model3():
    model_dir = ARTIFACTS_DIR / "model3_mt5_lora_best"
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    base = AutoModelForSeq2SeqLM.from_pretrained("google/mt5-small")
    m3 = PeftModel.from_pretrained(base, model_dir).to(DEVICE)
    m3.eval()
    return tok, m3


def bpe_encode(bpe_tok, text, sos_idx, eos_idx):
    return [sos_idx] + bpe_tok.encode(str(text)).ids[: MAX_LEN - 2] + [eos_idx]


def bpe_decode(bpe_tok, ids, pad_idx, sos_idx, eos_idx):
    clean = []
    for idx in ids:
        idx = int(idx)
        if idx == eos_idx:
            break
        if idx not in (pad_idx, sos_idx):
            clean.append(idx)
    return bpe_tok.decode(clean).strip()


def generate_m1(text, bpe_tok, pad_idx, sos_idx, eos_idx, m1):
    t0 = time.perf_counter()
    with torch.no_grad():
        src = torch.tensor([bpe_encode(bpe_tok, text, sos_idx, eos_idx)], dtype=torch.long, device=DEVICE)
        hidden, cell = m1.encoder(src)
        inp = torch.tensor([sos_idx], dtype=torch.long, device=DEVICE)
        out_ids = []
        for _ in range(MAX_GEN_LEN):
            logits, hidden, cell = m1.decoder(inp, hidden, cell)
            nxt = logits.argmax(dim=1)
            if nxt.item() == eos_idx:
                break
            out_ids.append(nxt.item())
            inp = nxt
    reply = bpe_decode(bpe_tok, out_ids, pad_idx, sos_idx, eos_idx)
    return reply, time.perf_counter() - t0


def generate_m2(text, bpe_tok, pad_idx, sos_idx, eos_idx, m2):
    t0 = time.perf_counter()
    with torch.no_grad():
        src = torch.tensor([bpe_encode(bpe_tok, text, sos_idx, eos_idx)], dtype=torch.long, device=DEVICE)
        src_mask = make_src_mask(src, pad_idx)
        enc_out = m2.encode(src, src_mask)
        trg_ids = [sos_idx]
        for _ in range(MAX_GEN_LEN):
            trg = torch.tensor([trg_ids], dtype=torch.long, device=DEVICE)
            dec_out = m2.decode(trg, enc_out, src_mask, make_trg_mask(trg, pad_idx))
            nxt = m2.projection(dec_out[:, -1, :]).argmax(dim=-1).item()
            if nxt == eos_idx:
                break
            trg_ids.append(nxt)
    reply = bpe_decode(bpe_tok, trg_ids, pad_idx, sos_idx, eos_idx)
    return reply, time.perf_counter() - t0


def generate_m3(text, mt5_tok, m3):
    t0 = time.perf_counter()
    lang = detect_language(text)
    prompt = f"reply in {'Arabic' if lang == 'ar' else 'English'}: {text}"
    inputs = mt5_tok(prompt, return_tensors="pt", max_length=48, truncation=True).to(DEVICE)
    with torch.no_grad():
        out = m3.generate(
            **inputs,
            max_new_tokens=MAX_GEN_LEN,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    reply = mt5_tok.decode(out[0], skip_special_tokens=True).strip()
    return reply, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Bonus 5.2: Local Documentation-Based RAG Pipeline (TF-IDF + Cosine Sim)
# ---------------------------------------------------------------------------
@st.cache_resource
def build_rag_index(doc_path: Path):
    """Split DOCUMENTATION.md by '##' headers and index chunks with TF-IDF."""
    text = doc_path.read_text(encoding="utf-8")
    raw_sections = re.split(r"(?m)^##\s+", text)
    chunks = []
    for sec in raw_sections[1:]:  # Skip intro before first '##'
        lines = sec.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        if body:
            chunks.append({"title": title, "content": body, "full_text": f"{title}\n{body}"})

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([c["full_text"] for c in chunks])
    return chunks, vectorizer, matrix


def retrieve_and_answer(question: str, chunks, vectorizer, matrix, top_k: int = 3, min_score: float = 0.08):
    """Retrieve top-k chunks by cosine similarity and return a strictly grounded answer."""
    q_vec = vectorizer.transform([question])
    sims = cosine_similarity(q_vec, matrix).flatten()
    top_indices = np.argsort(sims)[::-1][:top_k]

    retrieved = [
        {"title": chunks[i]["title"], "content": chunks[i]["content"], "score": float(sims[i])}
        for i in top_indices
    ]

    if not retrieved or retrieved[0]["score"] < min_score:
        answer = (
            "I could not find relevant information in `DOCUMENTATION.md` to answer that question. "
            "Try asking about the **models**, **datasets**, **evaluation metrics**, **how to use the app**, "
            "or **troubleshooting**."
        )
        return answer, retrieved, False

    best = retrieved[0]
    answer = f"**Based on _{best['title']}_ (similarity: {best['score']:.2f}):**\n\n{best['content']}"
    return answer, retrieved, True


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------
st.title("💬 Multilingual Neural Dialogue Generation (Arabic & English)")
st.caption(
    "NLP Final Project — Option 2 | Interactive Demo connected to **3 real trained models** "
    "+ **Documentation-Based RAG Chatbot** (Bonus Sections 5.1 & 5.2)"
)

tab_chat, tab_results, tab_rag = st.tabs([
    "💬 Chat & Compare Models",
    "📊 Model Results & Charts",
    "📚 Documentation RAG Chatbot",
])

# ---------------------------------------------------------------------------
# TAB 1: Interactive Model Demo & Side-by-Side Comparison
# ---------------------------------------------------------------------------
with tab_chat:
    st.subheader("Test the Three Trained Models Live")

    if "feedback_log" not in st.session_state:
        st.session_state.feedback_log = []
    if "prompt_text" not in st.session_state:
        st.session_state.prompt_text = "What do you usually do on weekends?"

    st.markdown("**Quick sample prompts:**")
    sample_cols = st.columns(4)
    samples = [
        "What do you usually do on weekends?",
        "I am so happy today, I got a new job!",
        "مرحبا! كيف حالك اليوم؟",
        "أنا سعيد جدا اليوم لأنني نجحت في الامتحان.",
    ]
    for col, s in zip(sample_cols, samples):
        if col.button(s, use_container_width=True):
            st.session_state.prompt_text = s

    user_text = st.text_area(
        "Enter your message (English or Arabic):",
        value=st.session_state.prompt_text,
        height=90,
        key="user_input_box",
    )

    choice_col, btn_col = st.columns([3, 1])
    model_choice = choice_col.selectbox(
        "Select model:",
        [
            "Compare All 3 Models",
            "Model 1: Seq2Seq LSTM (Traditional)",
            "Model 2: Transformer From Scratch (PyTorch)",
            "Model 3: Pretrained mT5-small + LoRA",
        ],
    )
    run_btn = btn_col.button("Generate Response", type="primary", use_container_width=True)

    if run_btn:
        if not user_text.strip():
            st.warning("Please enter a message first.")
        else:
            detected = detect_language(user_text)
            st.info(f"Detected input language: **{'Arabic (ar)' if detected == 'ar' else 'English (en)'}**")

            bpe_tok, pad_idx, sos_idx, eos_idx, m1, m2 = load_bpe_and_scratch_models()
            results = []

            if model_choice in ("Compare All 3 Models", "Model 1: Seq2Seq LSTM (Traditional)"):
                r1, t1 = generate_m1(user_text, bpe_tok, pad_idx, sos_idx, eos_idx, m1)
                results.append(("Model 1: Seq2Seq LSTM", r1 or "(empty)", t1, "Test PPL: 562.78"))

            if model_choice in ("Compare All 3 Models", "Model 2: Transformer From Scratch (PyTorch)"):
                r2, t2 = generate_m2(user_text, bpe_tok, pad_idx, sos_idx, eos_idx, m2)
                results.append(("Model 2: Transformer Scratch", r2 or "(empty)", t2, "Test PPL: 89.86"))

            if model_choice in ("Compare All 3 Models", "Model 3: Pretrained mT5-small + LoRA"):
                mt5_tok, m3 = load_model3()
                r3, t3 = generate_m3(user_text, mt5_tok, m3)
                results.append(("Model 3: mT5-small + LoRA", r3 or "(empty)", t3, "Test PPL: 32.63"))

            cols = st.columns(len(results))
            for col, (name, reply, elapsed, note) in zip(cols, results):
                with col:
                    st.markdown(f"### {name}")
                    st.success(reply)
                    st.caption(f"⏱️ {elapsed:.2f}s  |  {note}")

            st.session_state["last_outputs"] = {"input": user_text, "lang": detected, "results": results}

    # Feedback widget
    if "last_outputs" in st.session_state:
        st.divider()
        st.markdown("**Was this response helpful?**")
        f1, f2, f3 = st.columns([1, 1, 5])
        if f1.button("👍 Helpful"):
            st.session_state.feedback_log.append(
                {"input": st.session_state["last_outputs"]["input"], "rating": "Positive"}
            )
            st.toast("Thanks for your feedback! 👍")
        if f2.button("👎 Needs Work"):
            st.session_state.feedback_log.append(
                {"input": st.session_state["last_outputs"]["input"], "rating": "Negative"}
            )
            st.toast("Feedback recorded! 👎")
        if st.session_state.feedback_log:
            f3.caption(f"Session feedback count: {len(st.session_state.feedback_log)}")


# ---------------------------------------------------------------------------
# TAB 2: Quantitative Results & Saved Charts
# ---------------------------------------------------------------------------
with tab_results:
    st.subheader("Quantitative Evaluation & Model Comparison")
    res_csv = ARTIFACTS_DIR / "comparison_results.csv"
    if res_csv.exists():
        df_res = pd.read_csv(res_csv)
        st.markdown("#### Overall Test Metrics (50 Arabic + 50 English)")
        st.dataframe(df_res[df_res["Split"] == "Overall"].reset_index(drop=True), use_container_width=True)
        st.markdown("#### Breakdown by Language (Arabic vs. English)")
        st.dataframe(df_res[df_res["Split"] != "Overall"].reset_index(drop=True), use_container_width=True)
    else:
        st.warning("Run `05_evaluation_and_comparison.ipynb` first to generate `comparison_results.csv`.")

    c1, c2 = st.columns(2)
    loss_img = ARTIFACTS_DIR / "all_models_loss_curves.png"
    met_img = ARTIFACTS_DIR / "all_models_metrics.png"
    if loss_img.exists():
        c1.image(str(loss_img), caption="Validation Loss Curves (All 3 Models)", use_container_width=True)
    if met_img.exists():
        c2.image(str(met_img), caption="Test Metrics Comparison (%)", use_container_width=True)

    qual_csv = ARTIFACTS_DIR / "qualitative_examples.csv"
    if qual_csv.exists():
        st.markdown("#### Sample Qualitative Outputs")
        st.dataframe(pd.read_csv(qual_csv).head(10), use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 3: Bonus 5.2 — Documentation-Based RAG Chatbot
# ---------------------------------------------------------------------------
with tab_rag:
    st.subheader("Documentation-Based Chatbot (RAG System)")
    st.markdown(
        "Ask questions about **how this app works, the 3 models, datasets, tokenization, metrics, "
        "or troubleshooting**. Answers are strictly grounded in `DOCUMENTATION.md` using a local "
        "**TF-IDF + Cosine Similarity** retrieval pipeline."
    )

    if not DOC_PATH.exists():
        st.error("`DOCUMENTATION.md` not found in the project directory.")
    else:
        chunks, vectorizer, matrix = build_rag_index(DOC_PATH)
        st.caption(f"Knowledge base indexed: **{len(chunks)} sections** from `DOCUMENTATION.md`")

        if "rag_history" not in st.session_state:
            st.session_state.rag_history = []

        # Quick starter questions
        st.markdown("**Example questions:**")
        q_cols = st.columns(4)
        sample_qs = [
            "How do I use the app?",
            "What is the difference between Model 2 and Model 3?",
            "What datasets were used?",
            "What do BLEU-1 and Distinct-1 mean?",
        ]
        clicked_q = None
        for col, sq in zip(q_cols, sample_qs):
            if col.button(sq, key=f"rag_btn_{sq}", use_container_width=True):
                clicked_q = sq

        # Display chat history
        for msg in st.session_state.rag_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("retrieved"):
                    with st.expander("🔍 View retrieved documentation chunks & scores"):
                        for item in msg["retrieved"]:
                            st.markdown(f"**{item['title']}** — cosine similarity: `{item['score']:.3f}`")
                            st.caption(item["content"][:350] + ("..." if len(item["content"]) > 350 else ""))

        typed_q = st.chat_input("Ask a question about the project or app documentation...")
        user_q = clicked_q or typed_q

        if user_q:
            st.session_state.rag_history.append({"role": "user", "content": user_q})
            answer, retrieved, _ = retrieve_and_answer(user_q, chunks, vectorizer, matrix)
            st.session_state.rag_history.append(
                {"role": "assistant", "content": answer, "retrieved": retrieved}
            )
            st.rerun()
