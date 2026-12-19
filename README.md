# Multilingual Neural Dialogue Generation (Arabic & English)

**NLP Final Project — Option 2: Neural Dialogue Generation (Multilingual)**  
Supports **Arabic** and **English** with a **monolingual-per-language** response policy across three modeling approaches, plus **both Option 2 Bonus Extensions** (Interactive Streamlit App & Documentation-Based RAG Chatbot).

---

## Project Structure

```text
NLP project/
├── 01_eda_and_preprocessing.ipynb      # EDA, cleaning, balanced train/val/test splits
├── 02_model1_seq2seq_gru.ipynb         # Model 1: Seq2Seq LSTM + shared BPE tokenizer
├── 03_model2_transformer_scratch.ipynb # Model 2: Transformer Encoder-Decoder from scratch
├── 04_model3_mt5_finetune.ipynb        # Model 3: Pretrained google/mt5-small + LoRA
├── 05_evaluation_and_comparison.ipynb  # Unified evaluation, charts & qualitative examples
├── app.py                              # Bonus 5.1 (Interactive App) + 5.2 (RAG Chatbot)
├── DOCUMENTATION.md                    # Knowledge base for the Documentation RAG Chatbot
├── REPORT.md                           # Full project report (8 required sections + Bonus)
├── PRESENTATION_AND_QA.md              # 7-slide presentation plan + discussion Q&A sheet
├── requirements.txt                    # Python dependencies
├── data/
│   ├── arabic/                         # Raw Arabic Empathetic Conversations CSV
│   ├── English/                        # Raw DailyDialog CSVs (train/validation/test)
│   └── processed/                      # Unified splits (train=16k, val=2k, test=2k)
└── artifacts/                          # Saved tokenizer, best checkpoints, plots & CSVs
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Notebooks in Order (to reproduce from scratch)
1. `01_eda_and_preprocessing.ipynb` → creates `data/processed/*.csv`
2. `02_model1_seq2seq_gru.ipynb` → trains `artifacts/bpe_tokenizer.json` and Model 1
3. `03_model2_transformer_scratch.ipynb` → trains Model 2 (from scratch, no `nn.Transformer*`)
4. `04_model3_mt5_finetune.ipynb` → fine-tunes `google/mt5-small` with LoRA
5. `05_evaluation_and_comparison.ipynb` → outputs `comparison_results.csv`, `qualitative_examples.csv`, and plots

### 3. Launch the Interactive App + RAG Chatbot (Bonus 5.1 & 5.2)
```bash
streamlit run app.py
```

---

## Final Results Summary

| Model | Trainable Params | Train Time (CPU) | Test PPL ↓ | BLEU-1 ↑ | ROUGE-L ↑ | Distinct-1 ↑ | Distinct-2 ↑ | Same-Lang % ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Seq2Seq LSTM** | 5.95M | 55.98 min | 562.78 | 1.63 | 4.93 | 2.11 | 2.92 | 87.0% |
| **Model 2: Transformer Scratch** | 4.01M | **23.15 min** | 89.86 | **5.85** | **7.30** | 10.07 | 17.28 | **100.0%** |
| **Model 3: mT5-small + LoRA** | **688K (0.23%)** | 109.19 min | **32.63** | 3.34 | 5.87 | **16.96** | **25.28** | **100.0%** |

---

## AI-Tool Disclosure
Generative AI assistance (Antigravity) was used to help organize notebooks, debug PyTorch implementation details, build the Streamlit demo and local TF-IDF RAG pipeline, and assist with documentation drafting. All datasets were processed and all three models were trained and evaluated locally by the team, with every reported metric grounded in the saved outputs under `artifacts/`.
