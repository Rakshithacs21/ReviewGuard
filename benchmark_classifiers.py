import pandas as pd
import re
import numpy as np
from scipy.sparse import hstack
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("=" * 65)
print("BENCHMARKING 4 CLASSIFIERS ON FAKE REVIEW DATASET")
print("=" * 65)

# 1. Load data
data = pd.read_csv("fake_reviews_dataset.csv")
data["label"] = data["label"].map({"CG": 1, "OR": 0})
data = data.dropna(subset=["text_", "label"])

# 2. Preprocess text
def clean_text(text):
    text = str(text).lower().strip()
    return re.sub(r'\s+', ' ', text)

data["clean_text"] = data["text_"].apply(clean_text)

# 3. Stylometric features
def extra_features(text):
    text = str(text)
    total_chars = len(text) if len(text) > 0 else 1
    return pd.Series([sum(1 for c in text if c.isupper()) / total_chars, text.count('!')])

data[["caps_ratio", "exclamation_count"]] = data["text_"].apply(extra_features)

X_text = data["clean_text"]
X_extra = data[["caps_ratio", "exclamation_count"]].values
y = data["label"]

# Train/Test 80/20 split
X_text_tr, X_text_te, X_extra_tr, X_extra_te, y_tr, y_te = train_test_split(
    X_text, X_extra, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Dataset: {len(data)} total | Train: {len(y_tr)} | Test: {len(y_te)}")
print("Vectorizing with TF-IDF (1,2 n-grams, 20,000 features)...")

vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
X_tr_vec = vec.fit_transform(X_text_tr)
X_te_vec = vec.transform(X_text_te)

X_tr_combined = hstack([X_tr_vec, X_extra_tr])
X_te_combined = hstack([X_te_vec, X_extra_te])

models = {
    "Multinomial Naive Bayes": (MultinomialNB(), X_tr_vec, X_te_vec),
    "Passive-Aggressive": (PassiveAggressiveClassifier(max_iter=1000, random_state=42), X_tr_vec, X_te_vec),
    "Linear SVC": (LinearSVC(C=1.0, max_iter=2000, random_state=42), X_tr_vec, X_te_vec),
    "Tuned Logistic Regression": (LogisticRegression(C=5.0, max_iter=2000, solver='lbfgs', random_state=42), X_tr_combined, X_te_combined)
}

results = []
for name, (clf, xtr, xte) in models.items():
    print(f"Training {name}...")
    clf.fit(xtr, y_tr)
    pred = clf.predict(xte)
    acc = accuracy_score(y_te, pred) * 100
    prec = precision_score(y_te, pred) * 100
    rec = recall_score(y_te, pred) * 100
    f1 = f1_score(y_te, pred) * 100
    results.append({
        "Algorithm": name,
        "Accuracy": f"{acc:.2f}%",
        "Precision": f"{prec:.2f}%",
        "Recall": f"{rec:.2f}%",
        "F1-Score": f"{f1:.2f}%"
    })

print("\n" + "=" * 65)
print(f"{'Algorithm':<28} | {'Accuracy':<9} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8}")
print("-" * 65)
for r in results:
    print(f"{r['Algorithm']:<28} | {r['Accuracy']:<9} | {r['Precision']:<9} | {r['Recall']:<8} | {r['F1-Score']:<8}")
print("=" * 65)
