import pandas as pd
import re
import string
import pickle
import nltk
from scipy.sparse import hstack
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Download NLTK data only if it is missing (no internet needed otherwise)
for pkg, path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg)

data = pd.read_csv("fake_reviews_dataset.csv")
data["label"] = data["label"].map({"CG": 1, "OR": 0})
data = data.dropna(subset=["text_", "label"])

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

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

X_text = data["clean_text"]
X_extra = data[["caps_ratio", "exclamation_count"]].values
y = data["label"]

# Same split as training (same random_state), so these reviews were never used to train
_, X_text_test, _, X_extra_test, _, y_test = train_test_split(
    X_text, X_extra, y, test_size=0.2, random_state=42, stratify=y
)

# Load the SAVED model that your app uses (nothing is retrained or overwritten)
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

X_test = hstack([vectorizer.transform(X_text_test), X_extra_test])
pred = model.predict(X_test)

print("=" * 50)
print("FAKE REVIEW DETECTION - SAVED MODEL (model.pkl)")
print("=" * 50)
print("Test reviews:", len(y_test))
print("Accuracy: ", round(accuracy_score(y_test, pred), 4))
print("Precision:", round(precision_score(y_test, pred), 4))
print("Recall:   ", round(recall_score(y_test, pred), 4))
print("F1 score: ", round(f1_score(y_test, pred), 4))
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))