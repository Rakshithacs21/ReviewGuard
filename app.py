from flask import Flask, render_template, request, redirect, session, url_for
import pickle
import csv
import os
from datetime import datetime
import re
import string
import numpy as np
from scipy.sparse import hstack
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text


app = Flask(__name__)

app.secret_key = "reviewguard_secret_key_2026"


# =========================================================
# BASE DIRECTORY
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

HISTORY_PATH = os.path.join(
    BASE_DIR,
    "review_history.csv"
)

GENUINE_REVIEWS_PATH = os.path.join(
    BASE_DIR,
    "genuine_reviews.csv"
)

DB_PATH = os.path.join(BASE_DIR, "users.db")


# =========================================================
# DATABASE SETUP
# =========================================================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            product TEXT NOT NULL,
            review_text TEXT NOT NULL,
            status TEXT NOT NULL,
            trust_score INTEGER,
            sentiment TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)
    conn.commit()
    conn.close()

init_db()


# =========================================================
# LOAD MACHINE LEARNING MODEL
# =========================================================

model = None
vectorizer = None


try:

    print("================================")
    print("LOADING ML MODEL")
    print("================================")

    print("Model path:", MODEL_PATH)
    print("Vectorizer path:", VECTORIZER_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "model.pkl not found."
        )

    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "vectorizer.pkl not found."
        )

    if os.path.getsize(MODEL_PATH) == 0:
        raise ValueError(
            "model.pkl is empty."
        )

    if os.path.getsize(VECTORIZER_PATH) == 0:
        raise ValueError(
            "vectorizer.pkl is empty."
        )

    with open(
        MODEL_PATH,
        "rb"
    ) as file:

        model = pickle.load(file)


    with open(
        VECTORIZER_PATH,
        "rb"
    ) as file:

        vectorizer = pickle.load(file)


    print("ML MODEL LOADED SUCCESSFULLY")
    print("================================")


except Exception as e:

    print("================================")
    print("ML MODEL LOADING ERROR")
    print("================================")

    print(e)

    model = None
    vectorizer = None


# =========================================================
# LOAD SENTIMENT (OPINION MINING) MODEL - OLD TF-IDF MODEL
# (kept as a fallback if BERT cannot be loaded)
# =========================================================

SENTIMENT_MODEL_PATH = os.path.join(BASE_DIR, "sentiment_model.pkl")
SENTIMENT_VECTORIZER_PATH = os.path.join(BASE_DIR, "sentiment_vectorizer.pkl")

sentiment_model = None
sentiment_vectorizer = None

try:
    with open(SENTIMENT_MODEL_PATH, "rb") as file:
        sentiment_model = pickle.load(file)
    with open(SENTIMENT_VECTORIZER_PATH, "rb") as file:
        sentiment_vectorizer = pickle.load(file)
    print("SENTIMENT MODEL LOADED SUCCESSFULLY")
except Exception as e:
    print("SENTIMENT MODEL LOADING ERROR:", e)
    sentiment_model = None
    sentiment_vectorizer = None


# =========================================================
# LOAD BERT (TRANSFORMER) FOR OPINION MINING
# =========================================================

bert_sentiment = None

try:
    from transformers import pipeline

    bert_sentiment = pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment"
    )
    print("BERT SENTIMENT MODEL LOADED SUCCESSFULLY")
except Exception as e:
    print("BERT LOADING ERROR (old sentiment model will be used):", e)
    bert_sentiment = None


def stars_to_sentiment(label):
    stars = int(label.split()[0])
    if stars >= 4:
        return "positive"
    elif stars == 3:
        return "neutral"
    else:
        return "negative"


# =========================================================
# LOGIN
# =========================================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    error = ""

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        ).strip()


        if not username or not password:

            error = "Please enter both username and password."

        else:

            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()

            cursor.execute(
                "SELECT id, password_hash FROM users WHERE username = ?",
                (username,)
            )

            row = cursor.fetchone()
            conn.close()

            if row is None:

                error = "No account found with that username."

            elif not check_password_hash(row[1], password):

                error = "Incorrect password."

            else:

                session["user"] = username
                session["user_id"] = row[0]

                return redirect(
                    url_for("home")
                )


    return render_template(
        "login.html",
        error=error
    )


# =========================================================
# SIGNUP
# =========================================================

@app.route(
    "/signup",
    methods=["GET", "POST"]
)
def signup():

    error = ""

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()


        if not full_name or not username or not email or not password:

            error = "Please fill in all fields."

        elif len(password) < 4:

            error = "Password must be at least 4 characters."

        elif password != confirm_password:

            error = "Passwords do not match."

        else:

            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()

            cursor.execute(
                "SELECT id FROM users WHERE username = ? OR email = ?",
                (username, email)
            )

            existing_user = cursor.fetchone()

            if existing_user:

                error = "That username or email is already registered."

                conn.close()

            else:

                password_hash = generate_password_hash(password)

                cursor.execute(
                    "INSERT INTO users (full_name, username, email, password_hash) VALUES (?, ?, ?, ?)",
                    (full_name, username, email, password_hash)
                )

                conn.commit()

                new_user_id = cursor.lastrowid

                conn.close()

                session["user"] = username
                session["user_id"] = new_user_id

                return redirect(
                    url_for("home")
                )


    return render_template(
        "signup.html",
        error=error
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# =========================================================
# LOGIN CHECK
# =========================================================

def login_required():

    return "user" in session


# =========================================================
# READ REVIEW HISTORY
# =========================================================

def get_history():

    history = []


    if not os.path.exists(HISTORY_PATH):

        return history


    try:

        with open(
            HISTORY_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            reader = csv.reader(file)


            for row in reader:

                if len(row) >= 7:

                    history.append({

                        "product": row[0],

                        "review": row[1],

                        "prediction": row[2],

                        "trust": row[3],

                        "date": row[4],

                        "genuine_probability": row[5],

                        "fake_probability": row[6]

                    })


                elif len(row) >= 5:

                    prediction = row[2]

                    if "Fake" in prediction:

                        genuine_probability = 18
                        fake_probability = 82

                    else:

                        genuine_probability = 92
                        fake_probability = 8


                    history.append({

                        "product": row[0],

                        "review": row[1],

                        "prediction": prediction,

                        "trust": row[3],

                        "date": row[4],

                        "genuine_probability":
                            genuine_probability,

                        "fake_probability":
                            fake_probability

                    })


                elif len(row) >= 3:

                    prediction = (
                        "Fake"
                        if "Fake" in row[2]
                        else "Genuine"
                    )


                    if prediction == "Fake":

                        trust = 18

                        genuine_probability = 18

                        fake_probability = 82

                    else:

                        trust = 92

                        genuine_probability = 92

                        fake_probability = 8


                    history.append({

                        "product": row[0],

                        "review": row[1],

                        "prediction": prediction,

                        "trust": trust,

                        "date": "-",

                        "genuine_probability":
                            genuine_probability,

                        "fake_probability":
                            fake_probability

                    })


    except Exception as e:

        print(
            "History error:",
            e
        )


    return history


# =========================================================
# STATISTICS
# =========================================================

def get_stats():

    history = get_history()

    total = len(history)

    fake = 0

    genuine = 0


    for item in history:

        if item["prediction"] == "Fake":

            fake += 1

        elif item["prediction"] == "Genuine":

            genuine += 1


    if total > 0:

        genuine_percentage = round(
            (genuine / total) * 100
        )

        fake_percentage = round(
            (fake / total) * 100
        )

    else:

        genuine_percentage = 0

        fake_percentage = 0


    trust_scores = []

    for item in history:

        try:

            trust_scores.append(
                float(item["trust"])
            )

        except:

            pass


    if trust_scores:

        average_trust = round(
            sum(trust_scores) /
            len(trust_scores)
        )

    else:

        average_trust = 0


    return {

        "total": total,

        "fake": fake,

        "genuine": genuine,

        "genuine_percentage":
            genuine_percentage,

        "fake_percentage":
            fake_percentage,

        "average_trust":
            average_trust
    }


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/")
def home():

    if not login_required():

        return redirect(
            url_for("login")
        )


    stats = get_stats()

    history = get_history()


    recent_reviews = history[-5:]

    recent_reviews.reverse()


    return render_template(

        "index.html",

        username=session["user"],

        stats=stats,

        recent_reviews=recent_reviews

    )


# =========================================================
# ANALYZE REVIEW
# =========================================================

@app.route(
    "/analyze",
    methods=["GET", "POST"]
)
def analyze():

    if not login_required():

        return redirect(
            url_for("login")
        )


    result = None

    error = ""


    if request.method == "POST":

        product = request.form.get(
            "product",
            ""
        ).strip()

        review = request.form.get(
            "review",
            ""
        ).strip()


        if not product:

            error = (
                "Please select a product."
            )

        elif not review:

            error = (
                "Please enter a customer review."
            )

        else:

            try:

                if model is None:

                    raise RuntimeError(
                        "ML model could not be loaded."
                    )

                if vectorizer is None:

                    raise RuntimeError(
                        "TF-IDF vectorizer could not be loaded."
                    )


                # =================================================
                # PREPROCESS + TF-IDF + STYLE FEATURES
                # =================================================

                cleaned_review = clean_text(review)

                text_vector = vectorizer.transform(
                    [cleaned_review]
                )

                total_chars = len(review) if len(review) > 0 else 1
                caps_ratio = sum(1 for c in review if c.isupper()) / total_chars
                exclamation_count = review.count('!')

                extra_features_array = np.array([[caps_ratio, exclamation_count]])

                review_vector = hstack([text_vector, extra_features_array])


                # =================================================
                # PREDICTION
                # =================================================

                prediction = model.predict(
                    review_vector
                )[0]


                # =================================================
                # PROBABILITY
                # =================================================

                probabilities = model.predict_proba(
                    review_vector
                )[0]


                genuine_probability = 0

                fake_probability = 0


                for class_value, probability in zip(
                    model.classes_,
                    probabilities
                ):

                    if int(class_value) == 0:

                        genuine_probability = (
                            probability * 100
                        )

                    elif int(class_value) == 1:

                        fake_probability = (
                            probability * 100
                        )


                genuine_probability = round(
                    genuine_probability
                )

                fake_probability = round(
                    fake_probability
                )


                # =================================================
                # CLASSIFICATION
                # =================================================

                if int(prediction) == 1:

                    status = "Fake"

                else:

                    status = "Genuine"


                # =================================================
                # SPAM / SHOUTING STYLE OVERRIDE (RULE-BASED)
                # =================================================

                if caps_ratio > 0.4 or exclamation_count >= 4:

                    genuine_probability = min(genuine_probability, 25)
                    fake_probability = 100 - genuine_probability
                    status = "Fake"


                # =================================================
                # AI TRUST SCORE
                # =================================================

                trust_score = genuine_probability


                # =================================================
                # ML CONFIDENCE
                # =================================================

                confidence = round(
                    max(
                        genuine_probability,
                        fake_probability
                    )
                )


                # =================================================
                # TRUST LEVEL
                # =================================================

                if trust_score >= 80:

                    trust_level = "High"

                elif trust_score >= 50:

                    trust_level = "Medium"

                else:

                    trust_level = "Low"


                # =================================================
                # OPINION MINING (SENTIMENT)
                # Uses BERT if available, otherwise the old
                # TF-IDF + Logistic Regression sentiment model
                # =================================================

                sentiment = None

                if status == "Genuine":

                    if bert_sentiment is not None:

                        bert_out = bert_sentiment(
                            review,
                            truncation=True,
                            max_length=256
                        )[0]

                        sentiment = stars_to_sentiment(
                            bert_out["label"]
                        )

                    elif sentiment_model is not None and sentiment_vectorizer is not None:

                        sentiment_vector = sentiment_vectorizer.transform(
                            [cleaned_review]
                        )

                        sentiment = sentiment_model.predict(
                            sentiment_vector
                        )[0]


                # =================================================
                # SAVE TO SQL REVIEWS TABLE (linked to logged-in user)
                # =================================================

                conn = sqlite3.connect(DB_PATH)
                cursor = conn.cursor()

                cursor.execute(
                    "INSERT INTO reviews (user_id, product, review_text, status, trust_score, sentiment, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        session.get("user_id"),
                        product,
                        review,
                        status,
                        trust_score,
                        sentiment,
                        datetime.now().strftime("%Y-%m-%d %H:%M")
                    )
                )

                conn.commit()
                conn.close()


                # =================================================
                # SAVE GENUINE REVIEW (CSV)
                # =================================================

                if status == "Genuine":

                    with open(
                        GENUINE_REVIEWS_PATH,
                        "a",
                        newline="",
                        encoding="utf-8"
                    ) as file:

                        writer = csv.writer(file)

                        writer.writerow([

                            product,

                            review,

                            sentiment,

                            datetime.now().strftime(
                                "%Y-%m-%d %H:%M"
                            )

                        ])


                # =================================================
                # SAVE HISTORY (CSV)
                # =================================================

                with open(
                    HISTORY_PATH,
                    "a",
                    newline="",
                    encoding="utf-8"
                ) as file:

                    writer = csv.writer(file)

                    writer.writerow([

                        product,

                        review,

                        status,

                        trust_score,

                        datetime.now().strftime(
                            "%Y-%m-%d %H:%M"
                        ),

                        genuine_probability,

                        fake_probability

                    ])


                # =================================================
                # RESULT
                # =================================================

                result = {

                    "product": product,

                    "review": review,

                    "status": status,

                    "confidence": confidence,

                    "trust": trust_score,

                    "trust_level": trust_level,

                    "sentiment": sentiment,

                    "genuine_probability":
                        genuine_probability,

                    "fake_probability":
                        fake_probability

                }


            except Exception as e:

                print(
                    "================================"
                )

                print(
                    "ANALYSIS ERROR:"
                )

                print(
                    repr(e)
                )

                print(
                    "================================"
                )


                error = (
                    "Analysis failed: "
                    + str(e)
                )


    return render_template(

        "analyze.html",

        username=session["user"],

        result=result,

        error=error

    )


# =========================================================
# PRODUCTS
# =========================================================

@app.route("/products")
def products():

    if not login_required():

        return redirect(
            url_for("login")
        )


    history = get_history()

    base_products = [
        {"name": "iPhone 15", "category": "Smartphone", "price": "₹79,999", "icon": "📱"},
        {"name": "HP Pavilion", "category": "Laptop", "price": "₹55,000", "icon": "💻"},
        {"name": "boAt Headphones", "category": "Audio", "price": "₹1,999", "icon": "🎧"},
        {"name": "Samsung Galaxy S24", "category": "Smartphone", "price": "₹69,999", "icon": "📱"},
        {"name": "Sony WH-1000XM5", "category": "Audio", "price": "₹29,990", "icon": "🎵"},
        {"name": "Dell Inspiron", "category": "Laptop", "price": "₹62,000", "icon": "💻"},
    ]

    product_list = []

    for p in base_products:

        product_reviews = [
            item for item in history
            if item["product"] == p["name"]
        ]

        review_count = len(product_reviews)

        trust_scores = []

        for item in product_reviews:
            try:
                trust_scores.append(float(item["trust"]))
            except:
                pass

        if trust_scores:
            trust = round(sum(trust_scores) / len(trust_scores))
        else:
            trust = 0

        product_list.append({
            "name": p["name"],
            "category": p["category"],
            "price": p["price"],
            "icon": p["icon"],
            "trust": trust,
            "review_count": review_count
        })


    return render_template(

        "products.html",

        username=session["user"],

        products=product_list

    )


# =========================================================
# ANALYTICS
# =========================================================

@app.route("/analytics")
def analytics():

    if not login_required():

        return redirect(
            url_for("login")
        )


    stats = get_stats()

    history = get_history()


    genuine_probabilities = []

    fake_probabilities = []


    for item in history:

        try:

            genuine_probabilities.append(
                float(
                    item["genuine_probability"]
                )
            )

            fake_probabilities.append(
                float(
                    item["fake_probability"]
                )
            )

        except:

            pass


    if genuine_probabilities:

        average_genuine_probability = round(
            sum(genuine_probabilities) /
            len(genuine_probabilities)
        )

    else:

        average_genuine_probability = 0


    if fake_probabilities:

        average_fake_probability = round(
            sum(fake_probabilities) /
            len(fake_probabilities)
        )

    else:

        average_fake_probability = 0


    graph_history = history[-10:]


    graph_history.reverse()


    graph_labels = []

    graph_genuine = []

    graph_fake = []


    for index, item in enumerate(
        graph_history,
        start=1
    ):

        graph_labels.append(
            "Review " + str(index)
        )

        try:

            graph_genuine.append(
                int(
                    float(
                        item["genuine_probability"]
                    )
                )
            )

        except:

            graph_genuine.append(0)


        try:

            graph_fake.append(
                int(
                    float(
                        item["fake_probability"]
                    )
                )
            )

        except:

            graph_fake.append(0)


    # =====================================================
    # REVIEW GROWTH (rising graph)
    # =====================================================

    growth_window = history[-15:]

    start_count = len(history) - len(growth_window)

    growth_labels = []
    growth_values = []

    cumulative = start_count

    for item in growth_window:
        cumulative += 1
        growth_labels.append("R" + str(cumulative))
        growth_values.append(cumulative)

    max_growth = max(growth_values) if growth_values else 1

    growth_percentages = [
        round((v / max_growth) * 100) for v in growth_values
    ]


    return render_template(

        "analytics.html",

        username=session["user"],

        stats=stats,

        average_genuine_probability=
            average_genuine_probability,

        average_fake_probability=
            average_fake_probability,

        graph_labels=graph_labels,

        graph_genuine=graph_genuine,

        graph_fake=graph_fake,

        growth_labels=growth_labels,

        growth_values=growth_values,

        growth_percentages=growth_percentages

    )


# =========================================================
# HISTORY
# =========================================================

@app.route("/history")
def history():

    if not login_required():

        return redirect(
            url_for("login")
        )


    review_history = get_history()

    review_history.reverse()


    return render_template(

        "history.html",

        username=session["user"],

        history=review_history

    )


# =========================================================
# MY REVIEWS (per logged-in user, from SQL)
# =========================================================

@app.route("/my-reviews")
def my_reviews():

    if not login_required():

        return redirect(
            url_for("login")
        )

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT product, review_text, status, trust_score, sentiment, created_at FROM reviews WHERE user_id = ? ORDER BY id DESC",
        (session.get("user_id"),)
    )

    rows = cursor.fetchall()
    conn.close()

    my_reviews_list = []

    for row in rows:
        my_reviews_list.append({
            "product": row[0],
            "review": row[1],
            "status": row[2],
            "trust": row[3],
            "sentiment": row[4],
            "date": row[5]
        })

    return render_template(
        "my_reviews.html",
        username=session["user"],
        my_reviews=my_reviews_list
    )


# =========================================================
# ABOUT
# =========================================================

@app.route("/about")
def about():

    if not login_required():

        return redirect(
            url_for("login")
        )


    return render_template(

        "about.html",

        username=session["user"]

    )


# =========================================================
# RUN APPLICATION
# use_reloader=False stops Flask from starting twice, so the
# large BERT model is loaded only once (faster start, less memory).
# After editing app.py, restart manually with Ctrl+C then py app.py.
# =========================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True,

        use_reloader=False

    )