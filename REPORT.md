# Final Project Report — Multilingual Neural Dialogue Generation (Arabic & English)

**Course:** Natural Language Processing (NLP)  
**Selected Option:** Option 2 — Neural Dialogue Generation (Multilingual)  
**Institution:** Alexandria National University  
**Team Members:** _[Insert Team Member Names & IDs Here]_

---

## 1. Introduction

Conversational AI systems must understand a user's message and generate relevant, fluent, and contextually appropriate responses. In multilingual settings, supporting more than one script and morphology—such as **Arabic** (rich morphology, right-to-left script) and **English** (analytic grammar, left-to-right script)—adds substantial modeling complexity.

This project implements a complete **Multilingual Neural Dialogue Generation** system covering **Arabic** and **English**, enforcing a **monolingual-per-language** response policy (Arabic inputs receive Arabic replies; English inputs receive English replies). In accordance with Option 2 requirements, we implement, train, evaluate, and compare **three distinct sequence-to-sequence modeling approaches** on the exact same unified dataset splits:

1. **Model 1 — Traditional Seq2Seq (LSTM):** A classic 2-layer recurrent Encoder-Decoder baseline without attention.
2. **Model 2 — Transformer Implemented From Scratch (PyTorch):** A full Encoder-Decoder Transformer built manually in PyTorch without using `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`.
3. **Model 3 — Pretrained Multilingual Transformer (`google/mt5-small` + LoRA):** Fine-tuning a pretrained 101-language Transformer using Low-Rank Adaptation (`peft`) for CPU efficiency.

Beyond the core requirements, we also implement **both optional bonus extensions** for Option 2: an **interactive Streamlit application** connected to all three trained models (Section 5.1) and a **documentation-based RAG chatbot** with transparent retrieval scoring (Section 5.2).

---

## 2. Dataset Description

### 2.1 Selected Public Datasets
To support everyday general conversation in both English and Arabic, we combined two publicly available conversational corpora:

| Language | Dataset | Domain | Original Format |
| :--- | :--- | :--- | :--- |
| **English (`en`)** | `DailyDialog` | Everyday general conversations | Multi-turn `dialog` lists (`train.csv`, `validation.csv`, `test.csv`) |
| **Arabic (`ar`)** | `Arabic Empathetic Conversations` | Empathetic everyday dialogues | `(emotion, context, response)` rows |

### 2.2 Unified Balanced Splits
All training was performed on **CPU** (due to an AMD GPU without CUDA support). To ensure fair language representation and tractable training time, we constructed a balanced **20,000-pair** corpus (`10,000 Arabic + 10,000 English`) stored in `data/processed/` with a fixed seed (`SEED = 42`):

| Split | Arabic (`ar`) | English (`en`) | Total Pairs |
| :--- | :---: | :---: | :---: |
| **Train (`train.csv`)** | 8,000 | 8,000 | **16,000** |
| **Validation (`val.csv`)** | 1,000 | 1,000 | **2,000** |
| **Test (`test.csv`)** | 1,000 | 1,000 | **2,000** |

* **English splitting:** Preserved `DailyDialog`'s original `train / validation / test` boundaries and explicitly checked for cross-split duplicates to prevent dialogue leakage.
* **Arabic splitting:** Applied stratified sampling by `emotion` across train, validation, and test sets (rare emotions with `< 10` samples grouped into `other`).
* **Leakage verification:** Programmatic assertions confirmed **zero overlap** between train/val and train/test pairs.

### 2.3 Dataset Limitations and Biases
1. **Translation Artifacts (Arabic):** `Arabic Empathetic Conversations` is largely translated from the English *EmpatheticDialogues* dataset, so some samples contain literal idiom translations (e.g., *"أتعرق بالرصاص"* for *"sweat bullets"*).
2. **MSA vs. Dialect Bias (Arabic):** The Arabic corpus is predominantly Modern Standard Arabic (MSA); models trained on it reply in MSA rather than Egyptian or Gulf dialects.
3. **Pre-tokenized Formatting (English):** `DailyDialog` contains spaces before punctuation and inside contractions (e.g., `"don ' t"`, `"you ?"`).
4. **Domain Shift Between Languages:** Arabic pairs focus on personal empathetic stories, whereas English pairs span general everyday scenarios (work, travel, shopping, casual chat).
5. **Single-Turn Context Window:** To align both corpora uniformly and stay within CPU constraints, each example maps one context utterance to one response utterance.

---

## 3. Data Preprocessing & Tokenization

### 3.1 Language-Aware Preprocessing (`01_eda_and_preprocessing.ipynb`)
Rather than applying aggressive normalization or stripping punctuation blindly, we designed language-specific cleaning functions that **preserve punctuation** (`?`, `!`, `.`, `,`, `؟`, `،`) because punctuation encodes conversational intent:

* **English cleaning:** Unicode `NFC` normalization, control-character removal, repairing contraction spacing (`don ' t` → `don't`, `I ' m` → `I'm`), removing spaces before punctuation, ensuring a space after sentence-ending punctuation when glued to the next word, and collapsing redundant whitespace.
* **Arabic cleaning:** Unicode `NFC` normalization, control-character removal, removing Tatweel/Kashida elongation (`ـ`) and inconsistent diacritics (Tashkeel), fixing spaces before Arabic/Latin punctuation, and collapsing whitespace.
* **Quality filtering:** Removed empty entries, rows missing target-language characters, exact duplicate `(context, response)` pairs, and length outliers (`< 2` words or `> 50` words).

### 3.2 Tokenization Approaches Compared
We implemented and compared two distinct tokenization schemes:

| Property | Custom Shared BPE (Models 1 & 2) | mT5 SentencePiece (Model 3) |
| :--- | :--- | :--- |
| **Algorithm** | Byte-Level BPE (`tokenizers`) | Unigram SentencePiece (`AutoTokenizer`) |
| **Vocabulary Size** | **8,000** | **~250,100** |
| **Training Corpus** | Trained **only on `train.csv`** (no leakage) | Pretrained on mC4 (101 languages) |
| **Special Tokens** | `<pad>` (0), `<unk>` (1), `<sos>` (2), `<eos>` (3) | `<pad>` (0), `</s>` (1), `<unk>` (2) |
| **Artifact Path** | `artifacts/bpe_tokenizer.json` | Bundled in `artifacts/model3_mt5_lora_best/` |

The custom 8k BPE tokenizer handles both Arabic and English scripts without losing spaces or punctuation, while minimizing `<unk>` occurrences. However, `mT5`'s 250k SentencePiece vocabulary segments both Arabic roots and English words into significantly more compact, semantically meaningful subwords.

---

## 4. Model Architectures

### 4.1 Model 1: Traditional Seq2Seq LSTM (`02_model1_seq2seq_gru.ipynb`)
A classic recurrent Encoder-Decoder baseline **without attention**:
* **Encoder:** `Embedding(8000, 128)` → `Dropout(0.3)` → 2-layer `LSTM(128 → 256)`. Compresses the entire user message into a fixed-size final `(hidden, cell)` state.
* **Decoder:** `Embedding(8000, 128)` → `Dropout(0.3)` → 2-layer `LSTM(128 → 256)` initialized from the encoder's final state → `Linear(256 → 8000)`.
* **Teacher Forcing:** Ratio `0.5` during training, `0.0` during validation and inference.

```mermaid
flowchart LR
    A["Input Context (BPE IDs)"] --> B["Embedding (128)"]
    B --> C["2-Layer LSTM Encoder (256)"]
    C -->|"Fixed (h, c) State"| D["2-Layer LSTM Decoder (256)"]
    D --> E["Linear (256 -> 8000)"]
    E --> F["Predicted Response"]
```

### 4.2 Model 2: Transformer From Scratch (`03_model2_transformer_scratch.ipynb`)
A complete Encoder-Decoder Transformer built **100% from scratch in PyTorch** without `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`. Every component was written manually:
* **`InputEmbedding`**: Scales embeddings by $\sqrt{d_{\text{model}}}$.
* **`PositionalEncoding`**: Fixed sinusoidal sine/cosine encodings (non-trainable buffer `pe`).
* **`LayerNorm`**: Manual normalization across `d_model` with learnable `gamma` and `beta`.
* **`MultiHeadAttention`**: Manual `W_Q`, `W_K`, `W_V`, `W_O` projections, head splitting (`h = 4`, $d_k = 32$), Scaled Dot-Product Attention $\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$, masking (`-1e9`), and head concatenation.
* **`FeedForward`**: `Linear(128 → 512)` → `ReLU` → `Dropout(0.1)` → `Linear(512 → 128)`.
* **`ResidualConnection`**: Post-LN `LayerNorm(x + Dropout(sublayer(x)))`.
* **Masking**:
  * `make_src_mask`: Masks `<pad>` tokens in encoder self-attention and decoder cross-attention.
  * `make_trg_mask`: Combines target padding mask with a lower-triangular causal mask (`torch.tril`) so position $t$ cannot attend to future tokens $> t$.

```mermaid
flowchart LR
    A["Source Context"] --> B["InputEmbedding + PositionalEncoding"]
    B --> C["Encoder Stack (2x: Self-Attn + FFN)"]
    C -->|"K, V (enc_output)"| E["Decoder Stack (2x: Masked Self-Attn + Cross-Attn + FFN)"]
    D["Target Response (shifted)"] --> E
    E --> F["ProjectionLayer (128 -> 8000)"]
    F --> G["Predicted Response"]
```

### 4.3 Model 3: Pretrained `google/mt5-small` + LoRA (`04_model3_mt5_finetune.ipynb`)
* **Base Model:** `google/mt5-small` (**300,864,896** total parameters), a multilingual T5 Encoder-Decoder pretrained on 101 languages.
* **Parameter-Efficient Fine-Tuning (LoRA via `peft`):** Freezes base weights and injects trainable rank-16 matrices (`r=16`, `lora_alpha=32`, `lora_dropout=0.1`) into the attention `q` and `v` projections—resulting in only **688,128 trainable parameters (0.2287%)**.
* **Task Prefix:** Inputs are formatted as `"reply in Arabic: <context>"` or `"reply in English: <context>"` to guide monolingual generation. Target padding tokens are mapped to `-100` so the loss ignores padding.
* **Decoding Strategy:** Beam search (`num_beams=4`, `no_repeat_ngram_size=3`, `early_stopping=True`).

---

## 5. Model Training

All three models were trained on **CPU** with fixed random seed `42`, gradient clipping (`max_norm = 1.0`), `AdamW` optimization, and Early Stopping (saving only the best checkpoint by validation loss).

### 5.1 Training Configuration

| Hyperparameter | Model 1 (Seq2Seq LSTM) | Model 2 (Transformer Scratch) | Model 3 (mT5-small + LoRA) |
| :--- | :---: | :---: | :---: |
| **Total Parameters** | 5,947,200 | 4,006,208 | 300,864,896 |
| **Trainable Parameters** | 5,947,200 (100%) | 4,006,208 (100%) | **688,128 (0.23%)** |
| **Optimizer** | `AdamW` (`wd=1e-4`) | `AdamW` (`wd=1e-4`, `betas=(0.9,0.98)`) | `AdamW` (`wd=0.01`) |
| **Learning Rate** | `1e-3` | `5e-4` (+ `ReduceLROnPlateau`) | `5e-4` (+ linear warmup/decay) |
| **Batch Size** | 64 | 64 | 8 × 4 grad accum = **32** |
| **Max / Actual Epochs** | 15 / **12** (early stop) | 15 / **12** (early stop) | 3 / **3** |
| **Regularization** | Dropout `0.3` | Dropout `0.1`, label smoothing `0.1` | LoRA dropout `0.1` |
| **Training Time (CPU)** | 55.98 min | **23.15 min** | 109.19 min |

### 5.2 Loss Progression & Training Curves
* **Model 1:** Train loss fell from `6.8491` → `5.5053`; validation loss reached its minimum at **Epoch 9 (`6.2896`)**, triggering early stopping after Epoch 12.
* **Model 2:** Train loss fell from `6.9457` → `4.2025`; validation loss reached its minimum at **Epoch 9 (`4.4128`)**, triggering early stopping after Epoch 12. Notice how validation loss plateaued and slightly rose after Epoch 9 (`4.4170`, `4.4408`, `4.4650`), indicating mild overfitting—stopped cleanly by Early Stopping.
* **Model 3:** Train loss dropped steeply from `9.0393` → `4.3950`; validation loss improved steadily every epoch: `4.2423` → `3.5682` → **`3.4507`**.

Saved plots:
* `artifacts/model1_loss_curve.png`
* `artifacts/model2_loss_curve.png`
* `artifacts/model3_loss_curve.png`
* `artifacts/all_models_loss_curves.png`

### 5.3 Training Challenges Encountered
1. **CPU Compute Budget:** Training large hidden sizes (`hidden_size=1024`) on CPU would have taken several hours per model. Selecting compact architectures (`hidden_size=256`, `d_model=128`) and LoRA on `mT5-small` made full convergence achievable on CPU.
2. **Legacy `torchtext` Deprecation:** Tutorials using `torchtext.data.Field` / `BucketIterator` are incompatible with Python 3.13. Replaced with a modern PyTorch `Dataset`, `DataLoader`, and Hugging Face `tokenizers`.
3. **Transformer Cross-Attention Shape & Masking Bug:** Caught and fixed mismatched `q_len` vs `k_len`/`v_len` handling and masked attention output routing inside `MultiHeadAttention.forward`.
4. **Package Reload After Installing `sentencepiece`:** Restarted the Jupyter kernel so `transformers` properly detected the newly installed `sentencepiece` package.

---

## 6. Model Evaluation

### 6.1 Metrics Used
All three models were evaluated on the full test set for **Test Loss / Perplexity**, and on the same balanced subset of **100 test pairs** (`50 Arabic + 50 English`) in `05_evaluation_and_comparison.ipynb` for generation metrics:
* **Perplexity (PPL ↓):** $\exp(\text{Cross-Entropy Loss})$. Measures token-prediction uncertainty. *(Note: PPL is computed in each model's own vocabulary—8k for Models 1–2 vs. 250k for Model 3—making Model 3's lower PPL even more notable.)*
* **BLEU-1 (↑):** Unigram word overlap with brevity penalty.
* **ROUGE-L (↑):** Longest Common Subsequence (LCS) F1 score.
* **Distinct-1 / Distinct-2 (↑):** Percentage of unique unigrams and bigrams across all generated replies (diversity).
* **Same-Lang % (↑):** Percentage of replies written in the same language as the input (monolingual-per-language compliance).

### 6.2 Quantitative Results (`artifacts/comparison_results.csv`)

#### Overall Results (100 Test Pairs)

| Model | Test Loss ↓ | Test PPL ↓ | BLEU-1 ↑ | ROUGE-L ↑ | Distinct-1 ↑ | Distinct-2 ↑ | Same-Lang % ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Seq2Seq LSTM** | 6.3329 | 562.78 | 1.63 | 4.93 | 2.11 | 2.92 | 87.0% |
| **Model 2: Transformer Scratch** | 4.4982 | 89.86 | **5.85** | **7.30** | 10.07 | 17.28 | **100.0%** |
| **Model 3: mT5-small + LoRA** | **3.4853** | **32.63** | 3.34 | 5.87 | **16.96** | **25.28** | **100.0%** |

#### Breakdown by Language (Arabic vs. English)

| Model | Split | BLEU-1 ↑ | ROUGE-L ↑ | Distinct-1 ↑ | Distinct-2 ↑ | Same-Lang % ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Seq2Seq LSTM** | Arabic | 2.45 | 3.20 | 3.65 | 4.60 | 74.0% |
| **Model 1: Seq2Seq LSTM** | English | 0.81 | 6.65 | 1.00 | 2.00 | 100.0% |
| **Model 2: Transformer Scratch** | Arabic | **6.05** | **7.83** | **11.18** | **15.86** | **100.0%** |
| **Model 2: Transformer Scratch** | English | **5.66** | **6.78** | 9.35 | 18.14 | **100.0%** |
| **Model 3: mT5-small + LoRA** | Arabic | 2.68 | 5.75 | 10.64 | 15.22 | **100.0%** |
| **Model 3: mT5-small + LoRA** | English | 3.99 | 6.00 | **21.32** | **31.53** | **100.0%** |

Saved chart: `artifacts/all_models_metrics.png`.

### 6.3 Qualitative Examples (`artifacts/qualitative_examples.csv`)

| Lang | User Context | True Response | Model 1 (LSTM) | Model 2 (Transformer) | Model 3 (mT5+LoRA) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `ar` | قررت والدة صديقي العودة إلى المدرسة في سن الخمسين. | أوه رائع! لم يفت الاوان بعد. | هذا،! هل أن؟ | هذا رائع، هل كان هناك أي شيء؟ | هذا رائع. هل يبدو رائعة؟ |
| `ar` | أقامت عائلتي حفلة عيد ميلاد من أجلي العام الماضي... | واو هذا جميل جدا!!! أحب أنهم لم ينسوك! | هذا،! هل أن؟ | هذا رائع! هل كان هناك أي شيء آخر؟ | أوه، هذا رائع. |
| `ar` | لن أخبر أحدا. | كم عمر ابنك الآن؟ | `"I, I.."` *(wrong lang!)* | أوه، واو! هل كان هناك أي شيء؟ | هذا رائع. |
| `en` | What do you usually do on weekends? | *(manual prompt)* | `I, I..` | `I'm afraid I've been to the same.` | `I'm happy.` |
| `en` | I am so happy today, I got a new job! | *(manual prompt)* | `I, I..` | `I'm sorry, but I'm afraid I'm afraid...` | `I'm happy.` |

---

## 7. Model Comparison & Analysis

* **Which model achieved the best results?** No single model won every metric. **Model 3 (`mT5-small + LoRA`)** achieved the lowest **Test Perplexity (`32.63`)** and highest **overall diversity (`Distinct-1 = 16.96%`, `Distinct-2 = 25.28%`)**, especially on English (`21.32% / 31.53%`). **Model 2 (Transformer Scratch)** achieved the highest **lexical overlap (`BLEU-1 = 5.85%`, `ROUGE-L = 7.30%`)** and fastest training time.
* **Traditional vs. Transformer-based:** Replacing the non-attention LSTM with a Transformer reduced **Test Perplexity by 6.3×** (`562.78 → 89.86`), increased **BLEU-1 by 3.6×**, increased **Distinct-2 by 5.9×**, improved Arabic language compliance from **74% to 100%**, and **cut CPU training time in half** (`55.98 → 23.15 min`) thanks to parallel sequence processing.
* **Pretrained vs. Trained From Scratch:** `mT5-small + LoRA` reduced Test Perplexity by another **2.75×** (`89.86 → 32.63`) while updating only **0.23% (688K)** of its parameters. Why was its `BLEU-1` lower than Model 2's? Beam search combined with only 3 LoRA epochs caused Model 3 to emit **shorter, safer responses** (e.g., `"هذا رائع."`, `"I'm happy."`), triggering the BLEU brevity penalty.
* **Observed Limitations:**
  * *Model 1:* Severe information bottleneck without attention; repetitive punctuation/pronouns; occasional language switching on short Arabic prompts.
  * *Model 2:* Fluent syntax, but still relies on generic high-frequency empathetic templates (*"هذا رائع!"*) and occasional semantic mismatches on English prompts.
  * *Model 3:* High training cost per epoch on CPU (~36 min/epoch); safe/generic short responses under beam search (the classic *generic response problem* in open-domain dialogue).

---

## 8. Bonus Extensions (Section 5)

### 8.1 Interactive Web Application (`app.py`)
We built a three-tab **Streamlit** application directly connected to all three real trained checkpoints (`model1_seq2seq_lstm_best.pt`, `model2_transformer_scratch_best.pt`, and `model3_mt5_lora_best/`):
* **Chat & Compare Models:** Users enter any Arabic or English message (or click quick sample prompts), choose a single model or **"Compare All 3 Models"**, view the auto-detected language, generated replies, and inference latency, and record thumbs-up/thumbs-down feedback.
* **Model Results & Charts:** Displays `comparison_results.csv`, `all_models_loss_curves.png`, `all_models_metrics.png`, and `qualitative_examples.csv`.
* **Documentation RAG Chatbot:** Hosts the grounded Q&A chatbot described below.

### 8.2 Documentation-Based RAG Chatbot
To fulfill Section 5.2 without external API dependencies:
1. **Knowledge Base:** `DOCUMENTATION.md` documents the app, setup instructions, datasets, tokenization, all three models, evaluation metrics, results, limitations, and troubleshooting.
2. **Indexing & Retrieval Pipeline:** Splits `DOCUMENTATION.md` by Markdown `##` headers into self-contained chunks, vectorizes them with `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`, and ranks chunks using **cosine similarity**.
3. **Grounded Generation & Transparency:** Returns answers strictly grounded in the highest-scoring chunk and refuses to fabricate information if similarity falls below `0.08`. Every answer includes an expandable **"View retrieved documentation chunks & scores"** panel demonstrating the retrieval process live.

---

## 9. Conclusion & Future Work

This project delivered a complete end-to-end Multilingual Neural Dialogue Generation pipeline across Arabic and English, comparing a traditional Seq2Seq LSTM baseline, a Transformer implemented from scratch in PyTorch, and a LoRA fine-tuned pretrained `mT5-small` model under controlled, leakage-free splits. The empirical comparison clearly demonstrated the architectural advantages of attention and parallelism (Model 2 vs. Model 1) and the representational power of multilingual pretraining combined with parameter-efficient fine-tuning (Model 3 vs. Model 2).

**Future work** includes: (1) adding Bahdanau/Luong attention to Model 1, (2) experimenting with nucleus/top-$p$ sampling and repetition penalties to mitigate generic responses in Model 3, (3) incorporating multi-turn conversation history, and (4) scaling training to larger datasets and Egyptian/dialectal Arabic corpora on GPU.

---

## Academic Integrity & AI-Tool Disclosure

In accordance with the project's Academic Integrity policy, we explicitly disclose that generative AI assistance (Antigravity) was used to help structure notebooks, debug PyTorch bugs (e.g., `PositionalEncoding` buffer naming, `MultiHeadAttention` cross-attention shapes/masking, and deprecated `torchtext` replacement), build the Streamlit interface and local TF-IDF RAG pipeline, and assist with report drafting. All datasets were processed, all three models were trained and evaluated locally by the team on our own hardware, and every reported number is directly grounded in the generated notebook outputs and `artifacts/` files. All team members reviewed and understand the code, architectures, and results presented.
