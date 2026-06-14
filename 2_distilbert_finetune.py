# ============================================================
# IMDb Sentiment Classification — Part 2: DistilBERT Fine-tune
# Author: Syed Waseem Irfan | IIIT Kottayam
# Run on: Google Colab (Runtime → T4 GPU)
# ============================================================

# ── Install (run this cell first in Colab) ──────────────────
# !pip install transformers datasets torch scikit-learn

import time
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
    EarlyStoppingCallback,
)
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

set_seed(42)

# Verify GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ── 1. Load Dataset ─────────────────────────────────────────
print("\nLoading IMDb dataset...")
ds = load_dataset("imdb")
print(f"Train: {len(ds['train']):,}  |  Test: {len(ds['test']):,}")


# ── 2. Tokenization ─────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_batch(batch):
    """
    Tokenize a batch of texts.
    - truncation=True : clip reviews longer than max_length
    - padding='max_length' : pad shorter reviews
    - max_length=512 : BERT's maximum context window
    """
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=512,
    )

print("\nTokenizing dataset (this takes ~2 min)...")
tokenized = ds.map(tokenize_batch, batched=True, batch_size=256)
tokenized = tokenized.rename_column("label", "labels")
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
print("Tokenization complete.")

# Quick sanity check
sample = tokenized["train"][0]
print(f"\nSample input_ids shape  : {sample['input_ids'].shape}")
print(f"Sample attention_mask   : {sample['attention_mask'].sum().item()} real tokens out of 512")
print(f"Decoded first 20 tokens : {tokenizer.decode(sample['input_ids'][:20])}")


# ── 3. Load Model ───────────────────────────────────────────
print(f"\nLoading {MODEL_NAME} with classification head...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1},
)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable params : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


# ── 4. Metrics ──────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1"      : f1_score(labels, preds),
        "roc_auc" : roc_auc_score(labels, probs),
    }


# ── 5. Training Arguments ───────────────────────────────────
# These hyperparameters are critical for fine-tuning BERT:
# - learning_rate: MUST be tiny (2e-5) to avoid catastrophic forgetting
# - num_train_epochs: 2-3 is enough; more causes overfitting on IMDb
# - warmup_ratio: linearly increase LR from 0 for first 10% of steps
training_args = TrainingArguments(
    output_dir                  = "./distilbert_imdb",
    num_train_epochs            = 2,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 32,
    learning_rate               = 2e-5,
    weight_decay                = 0.01,
    warmup_ratio                = 0.1,
    eval_strategy               = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "f1",
    logging_dir                 = "./logs",
    logging_steps               = 100,
    fp16                        = (device == "cuda"),  # mixed precision on GPU
    report_to                   = "none",
    seed                        = 42,
)

trainer = Trainer(
    model           = model,
    args            = training_args,
    train_dataset   = tokenized["train"],
    eval_dataset    = tokenized["test"],
    compute_metrics = compute_metrics,
    callbacks       = [EarlyStoppingCallback(early_stopping_patience=1)],
)


# ── 6. Train ─────────────────────────────────────────────────
print("\nStarting fine-tuning...")
print("Expected time: ~25 min on Colab T4 GPU\n")
t0 = time.time()
trainer.train()
train_time = time.time() - t0
print(f"\nTraining complete in {train_time/60:.1f} minutes")


# ── 7. Evaluate ──────────────────────────────────────────────
print("\nFinal evaluation on test set...")
results = trainer.evaluate()
print(results)


# ── 8. Manual Predictions for Analysis ──────────────────────
print("\nRunning predictions on full test set for detailed analysis...")
pred_output = trainer.predict(tokenized["test"])
logits      = pred_output.predictions
labels      = pred_output.label_ids
preds       = np.argmax(logits, axis=-1)
probs       = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]

acc     = accuracy_score(labels, preds)
f1      = f1_score(labels, preds)
roc_auc = roc_auc_score(labels, probs)

print(f"\n{'='*40}")
print(f"  Accuracy : {acc*100:.2f}%")
print(f"  F1 Score : {f1:.4f}")
print(f"  ROC-AUC  : {roc_auc:.4f}")
print(f"{'='*40}")
print("\nDetailed Classification Report:")
print(classification_report(labels, preds,
                             target_names=["Negative", "Positive"]))


# ── 9. Confusion Matrix ──────────────────────────────────────
cm = confusion_matrix(labels, preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Predicted Neg", "Predicted Pos"],
            yticklabels=["Actual Neg", "Actual Pos"])
plt.title("DistilBERT Fine-tuned — Confusion Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix_bert.png", dpi=150)
plt.show()
print("Saved: confusion_matrix_bert.png")


# ── 10. Save results ─────────────────────────────────────────
results_bert = {
    "model"      : "DistilBERT (fine-tuned)",
    "accuracy"   : round(acc * 100, 2),
    "f1"         : round(f1, 4),
    "roc_auc"    : round(roc_auc, 4),
    "train_time" : round(train_time / 60, 1),
}
print("\nResults:", results_bert)


# ── 11. Custom Inference ─────────────────────────────────────
print("\n── Custom inference examples ──")
model.eval()

def predict(text: str) -> dict:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    ).to(device)
    model.to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    probs  = torch.softmax(outputs.logits, dim=-1)[0]
    label  = "POSITIVE" if probs[1] > probs[0] else "NEGATIVE"
    conf   = max(probs).item()
    return {"label": label, "confidence": f"{conf:.2%}"}

test_sentences = [
    "This film was an absolute masterpiece. The acting was superb!",
    "Terrible movie. Complete waste of two hours. I want a refund.",
    "Not bad at all. I actually enjoyed it more than I expected.",
    "It wasn't good. The plot was predictable and boring.",
    "The movie had some good moments but ultimately disappointed.",
]

for sent in test_sentences:
    result = predict(sent)
    print(f"\nText      : {sent}")
    print(f"Prediction: {result['label']} ({result['confidence']})")
