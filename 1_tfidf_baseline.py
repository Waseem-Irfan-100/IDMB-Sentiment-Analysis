# ============================================================
# IMDb Sentiment Classification — Part 1: TF-IDF Baseline
# Author: Syed Waseem Irfan | IIIT Kottayam
# ============================================================

# ── Install (run this cell first in Colab) ──────────────────
# !pip install datasets scikit-learn pandas numpy matplotlib seaborn

import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

# ── 1. Load Dataset ─────────────────────────────────────────
print("Loading IMDb dataset...")
ds = load_dataset("imdb")

train_texts  = ds["train"]["text"]
train_labels = ds["train"]["label"]
test_texts   = ds["test"]["text"]
test_labels  = ds["test"]["label"]

print(f"Train: {len(train_texts):,} samples")
print(f"Test : {len(test_texts):,} samples")
print(f"Label distribution (train): {pd.Series(train_labels).value_counts().to_dict()}")
print(f"\nSample review (first 300 chars):\n{train_texts[0][:300]}\n")


# ── 2. Text Preprocessing ───────────────────────────────────
def clean_text(text: str) -> str:
    """
    Clean raw IMDb review text.
    Steps:
      1. Lowercase
      2. Remove HTML tags  (<br />, <b>, etc.)
      3. Remove URLs
      4. Remove non-alphanumeric characters (keep spaces)
      5. Collapse multiple spaces
    """
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)          # HTML tags
    text = re.sub(r"http\S+|www\.\S+", "", text) # URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text)    # special chars
    text = re.sub(r"\s+", " ", text).strip()     # whitespace
    return text

print("Cleaning text...")
train_clean = [clean_text(t) for t in train_texts]
test_clean  = [clean_text(t) for t in test_texts]
print(f"Before: {train_texts[0][:100]}")
print(f"After : {train_clean[0][:100]}\n")


# ── 3. TF-IDF + Logistic Regression Pipeline ────────────────
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=80000,    # vocabulary cap
        ngram_range=(1, 2),    # unigrams + bigrams
        sublinear_tf=True,     # log normalization on TF
        min_df=3,              # ignore terms in < 3 docs
        max_df=0.90,           # ignore terms in > 90% docs
        strip_accents="unicode",
        analyzer="word",
    )),
    ("clf", LogisticRegression(
        C=5.0,                 # inverse regularization strength
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )),
])

print("Training TF-IDF + Logistic Regression...")
t0 = time.time()
pipe.fit(train_clean, train_labels)
train_time = time.time() - t0
print(f"Training time: {train_time:.1f}s")


# ── 4. Evaluate ──────────────────────────────────────────────
print("\nEvaluating on test set...")
preds = pipe.predict(test_clean)
probs = pipe.predict_proba(test_clean)[:, 1]

acc     = accuracy_score(test_labels, preds)
f1      = f1_score(test_labels, preds)
roc_auc = roc_auc_score(test_labels, probs)

print(f"\n{'='*40}")
print(f"  Accuracy : {acc*100:.2f}%")
print(f"  F1 Score : {f1:.4f}")
print(f"  ROC-AUC  : {roc_auc:.4f}")
print(f"{'='*40}")
print("\nDetailed Classification Report:")
print(classification_report(test_labels, preds,
                             target_names=["Negative", "Positive"]))


# ── 5. Confusion Matrix ──────────────────────────────────────
cm = confusion_matrix(test_labels, preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Predicted Neg", "Predicted Pos"],
            yticklabels=["Actual Neg", "Actual Pos"])
plt.title("TF-IDF + LR — Confusion Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix_tfidf.png", dpi=150)
plt.show()
print("Saved: confusion_matrix_tfidf.png")


# ── 6. Most Informative Features ────────────────────────────
feat_names = pipe["tfidf"].get_feature_names_out()
coefs      = pipe["clf"].coef_[0]

top_pos_idx = coefs.argsort()[-20:][::-1]
top_neg_idx = coefs.argsort()[:20]

print("\n Top 20 POSITIVE sentiment features:")
for idx in top_pos_idx:
    print(f"  {feat_names[idx]:<25}  weight={coefs[idx]:.3f}")

print("\n Top 20 NEGATIVE sentiment features:")
for idx in top_neg_idx:
    print(f"  {feat_names[idx]:<25}  weight={coefs[idx]:.3f}")

# Feature importance plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
pos_words    = [feat_names[i] for i in top_pos_idx[:15]]
pos_weights  = [coefs[i] for i in top_pos_idx[:15]]
neg_words    = [feat_names[i] for i in top_neg_idx[:15]]
neg_weights  = [coefs[i] for i in top_neg_idx[:15]]

axes[0].barh(pos_words[::-1], pos_weights[::-1], color="#2ecc71")
axes[0].set_title("Top Positive Features", fontweight="bold")
axes[0].set_xlabel("Logistic Regression Coefficient")

axes[1].barh(neg_words, [abs(w) for w in neg_weights], color="#e74c3c")
axes[1].set_title("Top Negative Features", fontweight="bold")
axes[1].set_xlabel("| Coefficient |")

plt.suptitle("TF-IDF + LR — Most Informative Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("feature_importance_tfidf.png", dpi=150)
plt.show()
print("Saved: feature_importance_tfidf.png")


# ── 7. Negation Analysis ─────────────────────────────────────
# Find samples where negation is present and check model accuracy
negation_words = ["not", "never", "no", "wasn't", "isn't",
                  "doesn't", "didn't", "won't", "can't", "couldn't"]

neg_indices = [i for i, t in enumerate(test_clean)
               if any(w in t.split() for w in negation_words)]

neg_preds  = [preds[i] for i in neg_indices]
neg_labels = [test_labels[i] for i in neg_indices]
neg_acc    = accuracy_score(neg_labels, neg_preds)

print(f"\nNegation analysis:")
print(f"  Samples containing negation words: {len(neg_indices):,}")
print(f"  Accuracy on negation samples     : {neg_acc*100:.2f}%")
print(f"  (vs overall accuracy             : {acc*100:.2f}%)")
print(f"  Gap (negation harder by)         : {(acc - neg_acc)*100:.2f}%")


# ── 8. Save results for comparison ──────────────────────────
results_tfidf = {
    "model"      : "TF-IDF + Logistic Regression",
    "accuracy"   : round(acc * 100, 2),
    "f1"         : round(f1, 4),
    "roc_auc"    : round(roc_auc, 4),
    "train_time" : round(train_time, 1),
    "neg_acc"    : round(neg_acc * 100, 2),
}
print("\nResults saved to results_tfidf dict for comparison script.")
print(results_tfidf)
