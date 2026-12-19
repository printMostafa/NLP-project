# Multilingual Neural Dialogue Generation — Application Documentation

This document serves as the official user guide and knowledge base for the **Documentation-Based RAG Chatbot** (Section 5.2 Bonus Extension).

## Project Overview
This application demonstrates **Option 2: Neural Dialogue Generation (Multilingual)** for **Arabic and English**. It generates conversational responses in the **same language as the user's input** (monolingual per language) using three neural sequence-to-sequence models trained and evaluated on the exact same unified dataset splits.

## How to Use the Application
To use the interactive application, run `streamlit run app.py` from the project directory. The app has three tabs:
1. **Chat & Compare Models**: Enter any Arabic or English message (or click a sample prompt), choose either a single model or **"Compare All 3 Models"**, and click **Generate Response**. The app automatically detects the input language, displays the generated reply, shows the inference time in seconds, and allows you to submit thumbs-up/thumbs-down feedback.
2. **Model Results & Charts**: View the quantitative comparison tables, training loss curves (`all_models_loss_curves.png`), evaluation metric bar chart (`all_models_metrics.png`), and sample qualitative outputs saved in `artifacts/`.
3. **Documentation RAG Chatbot**: Ask questions about how the app works, how to run it, what models are included, what datasets were used, or what the evaluation metrics mean. Every answer is strictly grounded in retrieved sections of this `DOCUMENTATION.md` file, and the retrieval scores are displayed for transparency.

## Input Language Support
The application supports two languages: **English (`en`)** and **Arabic (`ar`)**. Language detection checks whether the input text contains Unicode Arabic characters (`\u0600-\u06FF`). If Arabic characters are found, the input is treated as Arabic; otherwise, it is treated as English. All three models respond in the same language as the user's message.

## Datasets and Preprocessing
The system combines two publicly available conversational datasets into a balanced corpus of **20,000 dialogue pairs** (10,000 Arabic + 10,000 English):
- **English**: `DailyDialog` (general everyday conversations). Multi-turn dialogues were parsed into consecutive `(context, response)` pairs while preserving the original train, validation, and test boundaries to prevent data leakage.
- **Arabic**: `Arabic Empathetic Conversations` (empathetic everyday conversations, predominantly Modern Standard Arabic / MSA). Stratified splitting by emotion was applied.
- **Unified Splits (`data/processed/`)**: `train.csv` has **16,000** pairs (8,000 Arabic + 8,000 English), `val.csv` has **2,000** pairs (1,000 each), and `test.csv` has **2,000** pairs (1,000 each), with zero overlap between splits.
- **Language-Aware Preprocessing**: Punctuation is intentionally preserved (`?`, `!`, `.`, `,`, `؟`, `،`) because it encodes conversational intent. English spacing around contractions and punctuation was fixed (`don ' t` -> `don't`). Arabic Tatweel elongation and inconsistent diacritics (Tashkeel) were removed. Pairs shorter than 2 words or longer than 50 words and exact duplicates were removed.

## Tokenization Comparison
Two tokenization approaches are used in this project:
- **Custom Shared Multilingual BPE (Models 1 and 2)**: Trained exclusively on `train.csv` using Hugging Face `tokenizers` (`ByteLevel` BPE) with a vocabulary size of **8,000 tokens** and special tokens `<pad>` (0), `<unk>` (1), `<sos>` (2), and `<eos>` (3). Saved at `artifacts/bpe_tokenizer.json`.
- **Pretrained mT5 SentencePiece (Model 3)**: The official `google/mt5-small` Unigram SentencePiece tokenizer with **~250,100 multilingual tokens**, covering 101 languages including Arabic and English. It segments words into meaningful subwords more compactly than the small 8k BPE tokenizer.

## Model 1: Traditional Seq2Seq LSTM
Model 1 (`artifacts/model1_seq2seq_lstm_best.pt`) is a classic 2-layer Encoder-Decoder **LSTM** without attention, using `emb_dim=128`, `hidden_size=256`, `dropout=0.3`, and `teacher_forcing_ratio=0.5` during training. It has **5,947,200 trainable parameters** and trained for **12 epochs** (early stopping patience = 3) in **55.98 minutes** on CPU. Its best validation loss was **6.2896** (Val PPL 538.94) and test loss was **6.3329** (Test PPL 562.78). Because it compresses the entire input sentence into a single fixed-size hidden vector (information bottleneck), it tends to produce short, repetitive outputs such as `"I, I.."` or `"هذا،! هل أن؟"` and achieved **74% Same-Language %** on Arabic.

## Model 2: Transformer From Scratch (PyTorch)
Model 2 (`artifacts/model2_transformer_scratch_best.pt`) is a complete Encoder-Decoder Transformer implemented **from scratch in PyTorch** without using `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`. It implements `InputEmbedding`, sinusoidal `PositionalEncoding`, `LayerNorm`, `FeedForward`, `MultiHeadAttention` (with Scaled Dot-Product Attention), `ResidualConnection`, `Encoder`/`Decoder` stacks, source padding masks, and causal look-ahead masks (`torch.tril`). Hyperparameters: `d_model=128`, `num_heads=4`, `num_layers=2`, `d_ff=512`, `dropout=0.1`, `label_smoothing=0.1`. It has **4,006,208 trainable parameters**, trained for **12 epochs** in **23.15 minutes** on CPU (more than twice as fast as LSTM), achieved best validation loss **4.4128** (Val PPL 82.50), and test loss **4.4982** (Test PPL **89.86**).

## Model 3: Pretrained mT5-small with LoRA
Model 3 (`artifacts/model3_mt5_lora_best/`) fine-tunes **`google/mt5-small`** (300,864,896 total parameters) using **LoRA (Low-Rank Adaptation via `peft`)** with `r=16`, `lora_alpha=32`, `lora_dropout=0.1`, targeting attention `q` and `v` projections. Only **688,128 parameters (0.2287%)** are trainable, making CPU fine-tuning feasible. Inputs use an explicit language task prefix (`"reply in Arabic: ..."` or `"reply in English: ..."`). It trained for **3 epochs** with `batch_size=8`, `grad_accum_steps=4` (effective batch size 32), and learning rate `5e-4` in **109.19 minutes** on CPU. It achieved the lowest validation loss (**3.4507**, Val PPL 31.52) and test loss (**3.4853**, Test PPL **32.63**). Generation uses Beam Search (`num_beams=4`, `no_repeat_ngram_size=3`).

## Evaluation Metrics Explained
The project evaluates all three models on the same balanced test subset (50 Arabic + 50 English = 100 pairs) in `05_evaluation_and_comparison.ipynb`:
- **Perplexity (PPL)**: `exp(Cross-Entropy Loss)`. Lower is better; measures how confident the model is when predicting the next token.
- **BLEU-1**: Unigram word precision overlap between the generated reply and the reference reply, multiplied by a brevity penalty. Higher is better.
- **ROUGE-L**: Longest Common Subsequence (LCS) F1 score, measuring word-order and structural overlap. Higher is better.
- **Distinct-1 and Distinct-2**: Percentage of unique unigrams and bigrams across all generated replies. Higher is better; detects repetitive or generic responses.
- **Same-Lang %**: Percentage of generated replies containing characters of the same language as the input. Higher is better (target: 100%).

## Quantitative Comparison Results
Overall test results (`artifacts/comparison_results.csv`):
- **Model 1 (Seq2Seq LSTM)**: Test PPL **562.78**, BLEU-1 **1.63%**, ROUGE-L **4.93%**, Distinct-1 **2.11%**, Distinct-2 **2.92%**, Same-Lang **87.0%** (Arabic: 74.0%, English: 100.0%).
- **Model 2 (Transformer Scratch)**: Test PPL **89.86**, BLEU-1 **5.85%**, ROUGE-L **7.30%**, Distinct-1 **10.07%**, Distinct-2 **17.28%**, Same-Lang **100.0%** (Arabic: 100.0%, English: 100.0%).
- **Model 3 (mT5-small + LoRA)**: Test PPL **32.63**, BLEU-1 **3.34%**, ROUGE-L **5.87%**, Distinct-1 **16.96%**, Distinct-2 **25.28%**, Same-Lang **100.0%** (Arabic: 100.0%, English: 100.0%).

Key takeaway: Model 2 achieved the highest lexical overlap (BLEU-1 and ROUGE-L) and fastest CPU training time (23.15 min), while Model 3 achieved the lowest Perplexity (32.63) and highest response diversity (Distinct-1 16.96%, Distinct-2 25.28%) with only 0.23% trainable parameters.

## How the RAG Chatbot Works
The Documentation-Based Chatbot implements a lightweight, fully local **Retrieval-Augmented Generation (RAG)** pipeline:
1. **Knowledge Base**: `DOCUMENTATION.md` is split by Markdown `##` headers into self-contained document chunks.
2. **Indexing (TF-IDF)**: Each chunk is vectorized using `TfidfVectorizer` (word unigrams and bigrams) from `scikit-learn`.
3. **Retrieval**: When a user submits a question, it is transformed into the same TF-IDF vector space, and **cosine similarity** ranks every chunk. The **top-3 most relevant chunks** are retrieved along with their similarity scores.
4. **Grounded Response**: The chatbot returns an answer constructed directly from the highest-scoring retrieved section(s) and refuses to fabricate facts if the maximum similarity score falls below a minimum threshold (`0.08`). No external API key or internet connection is required.

## Known Limitations and Hardware Notes
All three models were trained on **CPU** (due to an AMD GPU without CUDA support). Consequently, training used a balanced 20,000-pair subset and compact architectures (`d_model=128`, `hidden_size=256`, LoRA on `mT5-small`). Both Model 2 and Model 3 occasionally produce safe, generic replies such as `"هذا رائع!"` or `"I'm happy."` — a well-known phenomenon in neural dialogue generation trained with maximum likelihood and greedy/beam decoding. The Arabic dataset is predominantly Modern Standard Arabic (MSA) and contains occasional translation artifacts from *EmpatheticDialogues*.

## User Feedback and Troubleshooting
In the **Chat & Compare Models** tab, users can click thumbs-up or thumbs-down buttons to record satisfaction feedback during the current session (stored in `st.session_state`). Common troubleshooting tips:
- **Streamlit not installed**: Run `pip install streamlit scikit-learn`.
- **Missing model files**: Ensure Notebooks 1, 2, 3, and 4 have been run so `artifacts/` contains `bpe_tokenizer.json`, `model1_seq2seq_lstm_best.pt`, `model2_transformer_scratch_best.pt`, and `model3_mt5_lora_best/`.
- **Slow Model 3 response**: Model 3 runs Beam Search (`num_beams=4`) on CPU, so a reply typically takes 3–8 seconds.
- **No internet on first run**: `google/mt5-small` weights are cached locally by Hugging Face after the first download in Notebook 4.
