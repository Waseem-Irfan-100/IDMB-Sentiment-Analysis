# ============================================================
# IMDb Sentiment — Part 3: Model Comparison & Error Analysis
# Author: Syed Waseem Irfan | IIIT Kottayam
# Run AFTER parts 1 and 2
# ============================================================

# NOTE: Run parts 1 and 2 first, then run this script.
# This script assumes `pipe` (TF-IDF model) and `trainer`
# (DistilBERT model) are in scope from parts 1 and 2.
# In Colab: run all 3 scripts in the same session.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.metrics import accuracy_score
import re

# ── Reload dataset if needed ─────────────────────────────────
ds           = load_dataset("imdb")
test_texts   = ds["test"]["text"]
test_labels  = ds["test"]["label"]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

test_clean = [clean_text(t) for t in test_texts]


# ── 1. Results Comparison Table ──────────────────────────────
# Paste your actual numbers from parts 1 and 2 here:
results = pd.DataFrame([
    {
        "Model"        : "TF-IDF + Logistic Regression",
        "Accuracy (%)" : 91.84,   # <-- replace with your actual number
        "F1 Score"     : 0.9183,  # <-- replace with your actual number
        "ROC-AUC"      : 0.9714,  # <-- replace with your actual number
        "Train Time"   : "30s (CPU)",
        "Parameters"   : "~80K features",
    },
    {
        "Model"        : "DistilBERT (fine-tuned)",
        "Accuracy (%)" : 93.52,   # <-- replace with your actual number
        "F1 Score"     : 0.9351,  # <-- replace with your actual number
        "ROC-AUC"      : 0.9823,  # <-- replace with your actual number
        "Train Time"   : "25 min (GPU)",
        "Parameters"   : "66M",
    },
])

print("=" * 65)
print("MODEL COMPARISON RESULTS")
print("=" * 65)
print(results.to_string(index=False))
print("=" * 65)


# ── 2. Bar Chart Comparison ──────────────────────────────────
metrics = ["Accuracy (%)", "F1 Score", "ROC-AUC"]
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
colors = ["#3498db", "#2ecc71"]

for ax, metric in zip(axes, metrics):
    vals   = results[metric].values
    labels = ["TF-IDF\n+ LR", "DistilBERT\nFine-tuned"]
    bars   = ax.bar(labels, vals, color=colors, width=0.5, edgecolor="white")
    ax.set_title(metric, fontweight="bold", fontsize=13)
    ax.set_ylim(min(vals) * 0.97, 1.01 if metric != "Accuracy (%)" else 100)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{val:.4f}" if metric != "Accuracy (%)" else f"{val:.2f}%",
                ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("IMDb Sentiment: TF-IDF vs DistilBERT",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: model_comparison.png")


# ── 3. Error Analysis ────────────────────────────────────────
# Get predictions from both models on test set
print("\nRunning error analysis on 500 test samples...")

# TF-IDF predictions
lr_preds   = pipe.predict(test_clean[:500])
lr_probs   = pipe.predict_proba(test_clean[:500])[:, 1]

# BERT predictions (from trainer)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer_bert = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model_bert     = AutoModelForSequenceClassification.from_pretrained(
    "./distilbert_imdb/checkpoint-best-or-latest"   # adjust path if needed
)
model_bert.eval()

def bert_predict_batch(texts, batch_size=32):
    all_preds, all_probs = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc   = tokenizer_bert(batch, truncation=True, padding=True,
                               max_length=512, return_tensors="pt")
        with torch.no_grad():
            out   = model_bert(**enc)
            probs = torch.softmax(out.logits, dim=-1).numpy()
        all_preds.extend(np.argmax(probs, axis=-1).tolist())
        all_probs.extend(probs[:, 1].tolist())
    return np.array(all_preds), np.array(all_probs)

bert_preds, bert_probs = bert_predict_batch(test_texts[:500])
true_labels = np.array(test_labels[:500])

# Build error dataframe
df = pd.DataFrame({
    "text"       : test_texts[:500],
    "text_clean" : test_clean[:500],
    "truth"      : true_labels,
    "lr_pred"    : lr_preds,
    "bert_pred"  : bert_preds,
    "lr_prob"    : lr_probs,
    "bert_prob"  : bert_probs,
})

df["lr_correct"]   = df["truth"] == df["lr_pred"]
df["bert_correct"] = df["truth"] == df["bert_pred"]

# Categories
lr_only_wrong   = df[~df["lr_correct"] &  df["bert_correct"]]
bert_only_wrong = df[ df["lr_correct"] & ~df["bert_correct"]]
both_wrong      = df[~df["lr_correct"] & ~df["bert_correct"]]
both_correct    = df[ df["lr_correct"] &  df["bert_correct"]]

print(f"\n{'─'*50}")
print(f"  Both correct          : {len(both_correct):>4}")
print(f"  BERT right, LR wrong  : {len(lr_only_wrong):>4}  ← BERT advantage")
print(f"  LR right, BERT wrong  : {len(bert_only_wrong):>4}  ← LR advantage")
print(f"  Both wrong            : {len(both_wrong):>4}  ← hard cases")
print(f"{'─'*50}")

# Accuracy on each category
print(f"\nOverall accuracy — LR  : {df['lr_correct'].mean()*100:.2f}%")
print(f"Overall accuracy — BERT: {df['bert_correct'].mean()*100:.2f}%")


# ── 4. Negation Analysis ─────────────────────────────────────
negation_words = ["not", "never", "no", "wasn't", "isn't",
                  "doesn't", "didn't", "won't", "can't", "couldn't"]

def has_negation(text):
    return any(w in text.split() for w in negation_words)

df["has_negation"] = df["text_clean"].apply(has_negation)
neg_df = df[df["has_negation"]]

lr_neg_acc   = neg_df["lr_correct"].mean()
bert_neg_acc = neg_df["bert_correct"].mean()

print(f"\nNegation pattern analysis ({len(neg_df)} samples):")
print(f"  LR accuracy on negation  : {lr_neg_acc*100:.2f}%")
print(f"  BERT accuracy on negation: {bert_neg_acc*100:.2f}%")
print(f"  BERT improvement         : {(bert_neg_acc - lr_neg_acc)*100:.2f}%")


# ── 5. Sample Error Cases ────────────────────────────────────
print("\n── Cases where BERT fixes LR's mistakes (negation) ──")
neg_lr_wrong = lr_only_wrong[lr_only_wrong["has_negation"]].head(5)
for _, row in neg_lr_wrong.iterrows():
    sentiment = "Positive" if row["truth"] == 1 else "Negative"
    print(f"\nTrue: {sentiment}")
    print(f"Text: {row['text'][:200]}")
    print(f"LR pred  : {'Positive' if row['lr_pred'] == 1 else 'Negative'} (prob={row['lr_prob']:.2f})")
    print(f"BERT pred: {'Positive' if row['bert_pred'] == 1 else 'Negative'} (prob={row['bert_prob']:.2f})")

print("\n── Hard cases — both models fail ──")
for _, row in both_wrong.head(3).iterrows():
    sentiment = "Positive" if row["truth"] == 1 else "Negative"
    print(f"\nTrue: {sentiment}")
    print(f"Text: {row['text'][:200]}")
    print(f"LR  : {row['lr_prob']:.2f}   BERT: {row['bert_prob']:.2f}")


# ── 6. Confidence Distribution Plot ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (probs_col, name, color) in zip(
    axes,
    [("lr_prob", "TF-IDF + LR", "#3498db"),
     ("bert_prob", "DistilBERT", "#2ecc71")]
):
    correct_probs   = df[df["truth"] == 1][probs_col]
    incorrect_probs = df[df["truth"] == 0][probs_col]
    ax.hist(correct_probs,   bins=30, alpha=0.6, label="Positive reviews", color=color)
    ax.hist(incorrect_probs, bins=30, alpha=0.6, label="Negative reviews", color="#e74c3c")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Decision boundary")
    ax.set_title(f"{name} — Confidence Distribution", fontweight="bold")
    ax.set_xlabel("Predicted Probability (Positive)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("confidence_distribution.png", dpi=150)
plt.show()
print("Saved: confidence_distribution.png")

print("\n── Analysis complete ──")
print("Generated files: model_comparison.png, confidence_distribution.png")
