from transformers import pipeline

sentiment = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

reviews = [
    "The camera quality is outstanding and battery life easily lasts a full day.",
    "Package arrived damaged and the laptop had scratches. Very disappointed.",
    "It works fine, nothing special.",
]

for r in reviews:
    out = sentiment(r)[0]
    print(out["label"], round(out["score"], 3), "|", r)