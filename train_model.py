import pandas as pd
import re
import string
import numpy as np
from scipy.sparse import hstack
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import pickle

nltk.download('stopwords')
nltk.download('wordnet')

# 1. Load dataset
data = pd.read_csv("fake_reviews_dataset.csv")
data["label"] = data["label"].map({"CG": 1, "OR": 0})
data = data.dropna(subset=["text_", "label"])

# 2. Text preprocessing (preserving linguistic n-gram context)
def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

data["clean_text"] = data["text_"].apply(clean_text)

# 3. NEW: "shouting style" features - computed on RAW text, before cleaning
def extra_features(text):
    text = str(text)
    total_chars = len(text) if len(text) > 0 else 1
    caps_ratio = sum(1 for c in text if c.isupper()) / total_chars
    exclamation_count = text.count('!')
    return pd.Series([caps_ratio, exclamation_count])

data[["caps_ratio", "exclamation_count"]] = data["text_"].apply(extra_features)

# 4. Train/test split (text and extra features split together, same rows)
X_text = data["clean_text"]
X_extra = data[["caps_ratio", "exclamation_count"]].values
y = data["label"]

X_text_train, X_text_test, X_extra_train, X_extra_test, y_train, y_test = train_test_split(
    X_text, X_extra, y, test_size=0.2, random_state=42, stratify=y
)

# 5. TF-IDF on the cleaned text with unigrams and bigrams
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
X_text_train_vec = vectorizer.fit_transform(X_text_train)
X_text_test_vec = vectorizer.transform(X_text_test)

# 6. Combine TF-IDF word features with the new numeric style features
X_train_final = hstack([X_text_train_vec, X_extra_train])
X_test_final = hstack([X_text_test_vec, X_extra_test])

# 7. Train tuned Logistic Regression model
model = LogisticRegression(C=5.0, max_iter=2000, solver='lbfgs')
model.fit(X_train_final, y_train)

# 8. Evaluate
y_pred = model.predict(X_test_final)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 9. Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("\nModel trained and saved successfully")