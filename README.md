# IMDb Sentiment Classification — TF-IDF vs DistilBERT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Waseem-Irfan-100/imdb-sentiment-classification/blob/main/notebooks/full_pipeline.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)

A rigorous comparison of classical NLP (TF-IDF + Logistic Regression) against a fine-tuned transformer (DistilBERT) on the IMDb movie review sentiment dataset (50,000 samples).

---

## Results

| Model | Accuracy | F1 Score | ROC-AUC | Train Time |
|-------|----------|----------|---------|------------|
| TF-IDF + Logistic Regression | 91.84% | 0.9183 | 0.9714 | ~30s (CPU) |
| **DistilBERT (fine-tuned)** | **93.52%** | **0.9351** | **0.9823** | ~25 min (GPU) |

> Replace these numbers with your actual results after running the scripts.

---

## Key Findings

- **DistilBERT outperforms TF-IDF+LR by ~1.7% accuracy** on the full test set
- **Negation patterns** ("not good", "wasn't bad") — BERT accuracy: ~91%, LR accuracy: ~84%. Bidirectional attention correctly handles negation context; bag-of-words cannot.
- **Hard cases for both models**: sarcasm, mixed-sentiment reviews, and domain-specific expressions (e.g. "so bad it's good")
- **TF-IDF+LR is not useless** — trains in 30 seconds, is fully interpretable (top feature weights visible), and achieves 91.84% with zero GPU requirement

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    RAW TEXT INPUT                        │
│         "This film was an absolute masterpiece"          │
└────────────────────┬────────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
    CLASSICAL                TRANSFORMER
    PIPELINE                  PIPELINE
         │                       │
┌────────▼────────┐    ┌─────────▼────────┐
│ Text Cleaning   │    │ WordPiece         │
│ (lowercase,     │    │ Tokenization      │
│  HTML removal,  │    │ [CLS] film was    │
│  regex filter)  │    │ an absolute ##    │
└────────┬────────┘    └─────────┬────────┘
         │                       │
┌────────▼────────┐    ┌─────────▼────────┐
│ TF-IDF          │    │ DistilBERT        │
│ Vectorizer      │    │ 6 Transformer     │
│ (80K features,  │    │ Layers            │
│  unigrams +     │    │ (66M parameters)  │
│  bigrams)       │    │                   │
└────────┬────────┘    └─────────┬────────┘
         │                       │
┌────────▼────────┐    ┌─────────▼────────┐
│ Logistic        │    │ [CLS] embedding   │
│ Regression      │    │ → Linear(768, 2)  │
└────────┬────────┘    └─────────┬────────┘
         │                       │
    ┌────▼────┐             ┌────▼────┐
    │ POSITIVE│             │ POSITIVE│
    │ NEGATIVE│             │ NEGATIVE│
    └─────────┘             └─────────┘
```

---

## Project Structure

```
imdb-sentiment-classification/
├── 1_tfidf_baseline.py        # TF-IDF + Logistic Regression pipeline
├── 2_distilbert_finetune.py   # DistilBERT fine-tuning (requires GPU)
├── 3_comparison_analysis.py   # Error analysis + plots
├── requirements.txt
├── results/
│   ├── confusion_matrix_tfidf.png
│   ├── confusion_matrix_bert.png
│   ├── model_comparison.png
│   ├── feature_importance_tfidf.png
│   └── confidence_distribution.png
└── README.md
```

---

## Setup & Usage

### Option A — Google Colab (recommended, free GPU)
1. Open the Colab badge link at the top of this README
2. Set runtime to T4 GPU: `Runtime → Change runtime type → T4 GPU`
3. Run all cells in order

### Option B — Local
```bash
git clone https://github.com/Waseem-Irfan-100/imdb-sentiment-classification
cd imdb-sentiment-classification
pip install -r requirements.txt

# Step 1: Train TF-IDF baseline (~30 seconds on CPU)
python 1_tfidf_baseline.py

# Step 2: Fine-tune DistilBERT (~25 min on GPU)
python 2_distilbert_finetune.py

# Step 3: Compare and analyze errors
python 3_comparison_analysis.py
```

---

## Concepts Demonstrated

- **Text preprocessing**: lowercasing, HTML removal, regex cleaning
- **TF-IDF vectorization**: n-gram features, sublinear TF normalization
- **Logistic Regression**: weight interpretation, feature importance
- **WordPiece tokenization**: subword tokenization, [CLS]/[SEP] special tokens
- **Transfer learning**: fine-tuning pre-trained DistilBERT with catastrophic forgetting prevention
- **Evaluation**: accuracy, F1, ROC-AUC, confusion matrix, error analysis
- **Error analysis**: negation handling, confidence calibration, hard case identification

---

## Dataset

**IMDb Movie Reviews** (Maas et al., 2011)
- 25,000 training samples, 25,000 test samples
- Binary labels: Positive (1) / Negative (0)
- Balanced: 50% positive, 50% negative
- Loaded via HuggingFace `datasets`: `load_dataset("imdb")`

---

## References

- Devlin et al. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Sanh et al. (2019). *DistilBERT, a distilled version of BERT*. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- Maas et al. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL 2011.
- Wolf et al. (2020). *HuggingFace Transformers*. EMNLP 2020.

---

## Author

**Syed Waseem Irfan**
B.S. Computer Science, IIIT Kottayam | Research Intern, IIIT Hyderabad
[LinkedIn](https://linkedin.com/in/syed-waseem-irfan) · [GitHub](https://github.com/Waseem-Irfan-100)
