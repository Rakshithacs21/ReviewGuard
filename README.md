# ReviewGuard: Automated Fake Review Identification and Filtering Using Opinion Mining

**B.E. Final Year Project (Phase-II) | Cambridge Institute of Technology, Bengaluru (2026-2027)**  
**Team:** P Cherishma, Rakshitha C S, Srilekha M, Prof. Arun P  
**Guide:** Ms. Lakshmi Shree M S, Assistant Professor

## Overview
ReviewGuard is a two-stage NLP and Opinion Mining web application built with Flask, Scikit-Learn, PyTorch, and HuggingFace Transformers:
1. **Stage 1 (Fake Review Filtering):** TF-IDF (unigrams + bigrams, `max_features=20000`, `sublinear_tf=True`) combined with raw stylistic features (`caps_ratio`, `exclamation_count`) fed into a tuned Logistic Regression classifier (`C=5.0`).
2. **Stage 2 (Opinion Mining):** Genuine reviews (`OR`) are routed to a pre-trained BERT multilingual sentiment model (`nlptown/bert-base-multilingual-uncased-sentiment`) to produce polarity, star ratings, and aspect-level product insights.

## Quick Start
```bash
pip install -r requirements.txt
python train_model.py
python check_all_accuracy.py
python app.py
```

## Google Colab
Upload `ReviewGuard_Colab_Demo.ipynb` and `fake_reviews_dataset.csv` to Google Colab to train, evaluate, and run interactive fake-review & opinion-mining predictions in the cloud.
