import time
import pandas as pd
import numpy as np
import re
import pickle
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from transformers import pipeline

print("=" * 65)
print("   REVIEWGUARD: COMPREHENSIVE PROJECT ACCURACY EVALUATION")
print("=" * 65)

# -------------------------------------------------------------
# 1. LOAD DATASET
# -------------------------------------------------------------
print("\n[1/3] Loading benchmark dataset (fake_reviews_dataset.csv)...")
data = pd.read_csv("fake_reviews_dataset.csv").dropna(subset=["text_", "label", "rating"])
data["fake_label"] = data["label"].map({"CG": 1, "OR": 0})

def rating_to_sentiment(r):
    if r >= 4:
        return "positive"
    elif r == 3:
        return "neutral"
    else:
        return "negative"

data["sentiment"] = data["rating"].apply(rating_to_sentiment)

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

data["clean_text"] = data["text_"].apply(clean_text)

def extra_features(text):
    text = str(text)
    total_chars = len(text) if len(text) > 0 else 1
    caps_ratio = sum(1 for c in text if c.isupper()) / total_chars
    return pd.Series([caps_ratio, text.count('!')])

data[["caps_ratio", "exclamation_count"]] = data["text_"].apply(extra_features)

# Train/Test Split (80% train, 20% test = 8,087 unseen reviews)
X_text = data["clean_text"]
X_extra = data[["caps_ratio", "exclamation_count"]].values
y_fake = data["fake_label"]

_, X_test_text, _, X_test_extra, _, y_test_fake, _, test_indices = train_test_split(
    X_text, X_extra, y_fake, data.index, test_size=0.2, random_state=42, stratify=y_fake
)

test_data = data.loc[test_indices]

# -------------------------------------------------------------
# 2. EVALUATE STAGE 1: FAKE REVIEW DETECTION (model.pkl)
# -------------------------------------------------------------
print("\n[2/3] Evaluating Stage 1: Fake Review Detection (model.pkl)...")
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

X_test_vec = vectorizer.transform(X_test_text)
X_test_final = hstack([X_test_vec, X_test_extra])

pred_fake = model.predict(X_test_final)

fake_acc = accuracy_score(y_test_fake, pred_fake)
fake_prec = precision_score(y_test_fake, pred_fake)
fake_rec = recall_score(y_test_fake, pred_fake)
fake_f1 = f1_score(y_test_fake, pred_fake)
fake_cm = confusion_matrix(y_test_fake, pred_fake)

print(f"      -> Unseen Test Reviews Evaluated: {len(y_test_fake)}")
print(f"      -> Accuracy : {fake_acc * 100:.2f}%")
print(f"      -> Precision: {fake_prec * 100:.2f}%")
print(f"      -> Recall   : {fake_rec * 100:.2f}%")
print(f"      -> F1-Score : {fake_f1 * 100:.2f}%")

# -------------------------------------------------------------
# 3. EVALUATE STAGE 2: OPINION MINING / BERT (GENUINE REVIEWS)
# -------------------------------------------------------------
print("\n[3/3] Evaluating Stage 2: Opinion Mining / BERT on Genuine Reviews...")
# As per system architecture, Opinion Mining is run exclusively on genuine reviews
genuine_test = test_data[test_data["label"] == "OR"]
# Sample 500 genuine reviews for quick evaluation
eval_sample = genuine_test.sample(min(500, len(genuine_test)), random_state=42)

bert = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    truncation=True,
    max_length=256
)

outs = bert(eval_sample["text_"].tolist(), batch_size=32)

def star_to_sent(l):
    s = int(l.split()[0])
    return "positive" if s >= 4 else ("neutral" if s == 3 else "negative")

pred_sent = [star_to_sent(o["label"]) for o in outs]
y_true_sent = eval_sample["sentiment"].tolist()

sent_acc = accuracy_score(y_true_sent, pred_sent)
sent_macro_f1 = f1_score(y_true_sent, pred_sent, average="macro")
sent_weighted_f1 = f1_score(y_true_sent, pred_sent, average="weighted")

print(f"      -> Genuine Reviews Evaluated: {len(eval_sample)}")
print(f"      -> Accuracy   : {sent_acc * 100:.2f}%")
print(f"      -> Macro F1   : {sent_macro_f1:.4f}")
print(f"      -> Weighted F1: {sent_weighted_f1:.4f}")

# -------------------------------------------------------------
# FINAL CONSOLIDATED SUMMARY
# -------------------------------------------------------------
print("\n" + "=" * 65)
print("                   FINAL ACCURACY SUMMARY")
print("=" * 65)
print(f"{'Task':<28} | {'Algorithm':<22} | {'Accuracy':<10}")
print("-" * 65)
print(f"{'1. Fake Review Detection':<28} | {'Tuned Logistic Reg.':<22} | {fake_acc*100:.2f}%")
print(f"{'2. Opinion Mining (Genuine)':<28} | {'BERT Transformer':<22} | {sent_acc*100:.2f}%")
print("=" * 65)
print("\nEvaluation completed successfully!\n")
