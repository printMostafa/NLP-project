# Presentation Outline (5–7 Minutes) & Individual Discussion Q&A Guide

---

## Part A: 7-Slide Presentation Plan

### Slide 1 — Title & Team (~30 sec)
* **Title:** Multilingual Neural Dialogue Generation (Arabic & English)
* **Option:** Option 2 — Neural Dialogue Generation (Monolingual per language)
* **Team Members & IDs**

### Slide 2 — Problem & Dataset (~1 min)
* Goal: Generate relevant responses in the **same language** as the input (Arabic → Arabic, English → English).
* **Datasets:** `DailyDialog` (EN) + `Arabic Empathetic Conversations` (AR).
* **Balanced Splits (`SEED=42`):** `16,000` Train / `2,000` Val / `2,000` Test (50% AR / 50% EN, zero leakage).
* **Language-aware cleaning:** Preserved punctuation (`?`, `!`, `؟`), fixed `DailyDialog` contraction spaces, stripped Arabic Tatweel/Tashkeel.

### Slide 3 — Tokenization & The 3 Models (~1 min)
* **Shared BPE (8k vocab)** for Models 1 & 2 vs. **mT5 SentencePiece (250k vocab)** for Model 3.
* **Model 1:** 2-layer Seq2Seq LSTM (no attention) — `5.95M` trainable params.
* **Model 2:** Transformer Encoder-Decoder **From Scratch in PyTorch** (zero `nn.Transformer*` / `nn.MultiheadAttention`) — `4.01M` trainable params.
* **Model 3:** Pretrained `google/mt5-small` + **LoRA** (`0.23%` trainable = `688K` params).

### Slide 4 — Training Curves & Efficiency (~1 min)
* *Insert `artifacts/all_models_loss_curves.png`.*
* Highlight CPU efficiency: Model 2 (**23.15 min**) was **2.4× faster** than Model 1 (**55.98 min**).
* Model 3 converged steadily in 3 epochs (`4.24 → 3.57 → 3.45` Val Loss) in **109.19 min**.

### Slide 5 — Quantitative Comparison (~1 min)
* *Insert `artifacts/all_models_metrics.png` and summary table:*
  * **Test PPL ↓:** LSTM `562.78` → Transformer `89.86` → **mT5+LoRA `32.63`**
  * **BLEU-1 / ROUGE-L ↑:** LSTM `1.63 / 4.93` → **Transformer `5.85 / 7.30`** → mT5+LoRA `3.34 / 5.87`
  * **Distinct-1 / Distinct-2 ↑:** LSTM `2.11 / 2.92` → Transformer `10.07 / 17.28` → **mT5+LoRA `16.96 / 25.28`**
  * **Same-Lang % ↑:** LSTM `87%` *(74% AR)* → **Transformer `100%`** → **mT5+LoRA `100%`**

### Slide 6 — Live Demo (Interactive App + RAG Chatbot) (~1.5 min)
* Run `streamlit run app.py`:
  1. Test one **English** prompt and one **Arabic** prompt using **"Compare All 3 Models"**.
  2. Switch to **Documentation RAG Chatbot** tab and ask: *"What is the difference between Model 2 and Model 3?"* — expand the retrieved chunks box to show cosine similarity scores!

### Slide 7 — Key Takeaways & Limitations (~30 sec)
* Attention + Parallelism (Model 2) crushed the non-attention LSTM baseline in both quality and speed.
* Pretraining + LoRA (Model 3) achieved the lowest Perplexity & highest diversity with only 0.23% trainable weights.
* Known limitation: *generic/safe response problem* (`"هذا رائع!"`, `"I'm happy."`) due to beam/greedy decoding and CPU-sized datasets.

---

## Part B: Quick Q&A Cheat Sheet (For the Individual Discussion — 6 Points!)

1. **ليه دمجتم العربي والإنجليزي في CSV واحد؟**
   > لأن المشروع طالب موديل واحد متعدد اللغات يرد بنفس لغة الإدخال (Monolingual per language). الدمج والـ Shuffle بيخلي كل Batch فيه اللغتين سوا (50/50) عشان الموديل ما يتحيزش للغة، واحتفظنا بعمود `lang` عشان نقيم العربي لوحده والإنجليزي لوحده.

2. **ليه ما مسحتوش علامات الترقيم في الـ Preprocessing؟**
   > لأن علامات الترقيم (`?`, `!`, `؟`) بتحدد نوع الجملة (سؤال vs تعجب vs خبر)، فمسحها بيضيّع معنى الحوار.

3. **إيه الفرق بين `nn.Transformer` واللي عملتوه في Model 2؟**
   > ممنوع استخدام `nn.Transformer*` أو `nn.MultiheadAttention`. كتبنا كل حاجة بإيدنا في PyTorch: `InputEmbedding`, `PositionalEncoding` (sin/cos), `LayerNorm`, `FeedForward`, `MultiHeadAttention` بالـ Scaled Dot-Product Attention، `ResidualConnection`, `Encoder`, `Decoder`, و `src_mask` + `causal trg_mask` (`torch.tril`).

4. **ليه الـ Cross-Attention في الـ Decoder بتاخد `Q` من الـ Decoder و `K, V` من الـ Encoder؟**
   > عشان كل كلمة الموديل بيولّدها في الرد (`Q`) تدور في كلمات سؤال المستخدم (`K, V`) وتاخد منها السياق المناسب، وعلشان طول الرد (`q_len`) ممكن يختلف عن طول السؤال (`k_len`).

5. **ليه استخدمتوا LoRA مع `mT5-small`؟**
   > لأن `mT5-small` فيه 300M parameter وتدريبه كامل على CPU بطيء وتقيل على الـ RAM. الـ LoRA بيثبّت الأوزان الأصلية ويدرب مصفوفات صغيرة بس على `q` و `v` — يعني **688K parameter (0.23%)** فقط!

6. **إيه الفرق بين `Epoch` و `Batch` و `Step`؟**
   > الـ **Batch** هو مجموعة صغيرة من البيانات بتدخل سوا (64 في Model 1/2، و 8 في Model 3). الـ **Step** هو تدريب Batch واحد (`16,000 / 8 = 2,000 steps`). الـ **Epoch** هو مرور الموديل على الداتا كلها مرة واحدة.

7. **ليه `BLEU-1` بتاع Model 3 أقل من Model 2 مع إن الـ Perplexity بتاعه أحسن بكتير؟**
   > لأن `mT5` مع Beam Search طلع ردود أقصر وأأمن (زي `"I'm happy."` و `"هذا رائع!"`)، فـ **Brevity Penalty** في الـ BLEU نزل درجته، رغم إنه أعلى بكتير في **التنوع (`Distinct-1/2`)** وأقل بكتير في **الـ Perplexity (`32.63`)**.

8. **الـ RAG Chatbot اللي في البونص شغال إزاي؟**
   > بيقسم `DOCUMENTATION.md` لأجزاء حسب الـ `##` headers، يحولهم لـ vectors بـ **TF-IDF** (`scikit-learn`)، ولما المستخدم يسأل سؤال بيحسب **Cosine Similarity** ويرجع أكتر 3 أجزاء مرتبطين بالسؤال مع درجاتهم، ولو الدرجة أقل من `0.08` بيرفض يألف إجابة.
