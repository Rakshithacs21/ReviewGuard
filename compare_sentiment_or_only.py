import time
import pandas as pd
import re
import string
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import pipeline

for pkg, path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg)

N = 2000   # number of genuine test reviews to score

data = pd.read_csv("fake_reviews_dataset.csv")
data = data.dropna(subset=["text_", "rating"])

def rating_to_sentiment(rating):
    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"

data["sentiment"] = data["rating"].apply(rating_to_sentiment)

# Same split as training, so these reviews are unseen by the old model.
# Filter to genuine (OR) reviews AFTER the split.
_, test = train_test_split(data, test_size=0.2, random_state=42, stratify=data["sentiment"])
test = test[test["label"] == "OR"]
test = test.sample(min(N, len(test)), random_state=1)
y_true = test["sentiment"].tolist()
texts = test["text_"].astype(str).tolist()
print("Genuine test reviews used:", len(texts), flush=True)

# ---- Old model ----
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

old_model = pickle.load(open("sentiment_model.pkl", "rb"))
old_vec = pickle.load(open("sentiment_vectorizer.pkl", "rb"))
old_pred = old_model.predict(old_vec.transform(test["text_"].apply(clean_text)))
print("Old model done.", flush=True)

# ---- BERT, scored in chunks with progress ----
bert = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")

def stars_to_sentiment(label):
    stars = int(label.split()[0])
    if stars >= 4:
        return "positive"
    elif stars == 3:
        return "neutral"
    else:
        return "negative"

bert_pred = []
start = time.time()
for i in range(0, len(texts), 25):
    chunk = texts[i:i + 25]
    outs = bert(chunk, batch_size=25, truncation=True, max_length=256)
    bert_pred += [stars_to_sentiment(o["label"]) for o in outs]
    print(f"BERT scored {len(bert_pred)}/{len(texts)}  ({int(time.time() - start)}s elapsed)", flush=True)

# ---- Compare ----
for name, pred in [
    ("OLD MODEL (TF-IDF + Logistic Regression)", old_pred),
    ("BERT (transformer)", bert_pred),
]:
    print("=" * 60)
    print(name)
    print("=" * 60)
    print("Accuracy:", round(accuracy_score(y_true, pred), 4))
    print("Macro F1:", round(f1_score(y_true, pred, average="macro"), 4))
    print(classification_report(y_true, pred, zero_division=0))