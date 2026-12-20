# AI Job Scam Detection System

A final-year project that analyzes a job advertisement's text (and optional
company/contact info) and outputs a **Scam Probability** with plain-language
**reasons**, combining rule-based red-flag detection with an NLP classifier.

---

## 1. Project Status & Honesty Note (read this first)

Every module here is tested and runnable end-to-end: rule-based feature
extraction, TF-IDF text processing, model training/comparison, and the
Streamlit dashboard.

**On the dataset:** a real, well-known public dataset for this exact task
exists — the **EMSCAD dataset**, distributed on Kaggle as *"Real or Fake
Job Postings"* (~18,000 postings, ~800 labeled fraudulent). This container
has no internet access to Kaggle, so it couldn't be downloaded here. What's
included instead:

- A **synthetic, template-based dataset** (`datasets/generate_dataset.py`)
  so the whole pipeline runs and demos immediately. It includes label
  noise and borderline/noisy examples on purpose, so the training metrics
  aren't an artificially perfect 100% — but it's still synthetic text, not
  real scam postings, and should **not** be reported as your final result.
- A ready-made loader, `load_emscad_csv()`, that maps EMSCAD's actual
  column names to what this project expects. Download `fake_job_postings.csv`
  from Kaggle and run:
  ```
  python prediction/train.py --csv fake_job_postings.csv --emscad
  ```
  Report only metrics from that run in your final FYP submission.

---

## 2. System Architecture

```
        Job Ad Text (pasted or uploaded .txt/.pdf)
                        │
                        ▼
        ┌───────────────────────────────┐
        │  Rule-Based Feature Extraction  │  features/feature_extractor.py
        │  (urgency, payment requests,     │
        │   too-good-to-be-true, vague     │
        │   role, personal-info requests,  │
        │   free email domain, etc.)       │
        └───────────────┬───────────────┘
                        │
        ┌───────────────┴───────────────┐
        ▼                                 ▼
┌──────────────────┐           ┌──────────────────────┐
│  TF-IDF Text        │           │  Structured Red-Flag    │
│  Vectorization       │           │  Feature Vector          │  nlp/text_processor.py
└──────────┬────────┘           └───────────┬──────────┘
           └───────────────┬────────────────┘
                            ▼
                ┌──────────────────────┐
                │  Combined Feature       │
                │  Matrix (hstack)         │
                └───────────┬───────────┘
                            ▼
                ┌──────────────────────┐
                │  ML Classifier          │   prediction/scam_model.py
                │  (LogReg/RF/XGB/LGBM)   │
                └───────────┬───────────┘
                            ▼
                ┌──────────────────────┐
                │  Scam Probability       │
                │  + Verdict + Reasons     │
                └───────────┬───────────┘
                            ▼
                ┌──────────────────────┐
                │  Streamlit Dashboard    │   app.py
                │  + SQLite Logging        │   database/db.py
                └──────────────────────┘
```

---

## 3. Project Structure

```
job_scam_detector/
│
├── app.py                       # Streamlit dashboard (main entry point)
├── requirements.txt
├── README.md
│
├── data/                        # SQLite DB lives here at runtime
├── models/                      # Saved model, TF-IDF vectorizer, scaler, metrics.json
├── datasets/
│   ├── generate_dataset.py      # Synthetic dataset + EMSCAD loader
│   └── synthetic_job_scam_dataset.csv   (generated on first train run)
│
├── features/
│   └── feature_extractor.py     # Rule-based red-flag detection (the "reasons" engine)
│
├── nlp/
│   └── text_processor.py        # TF-IDF vectorizer wrapper
│
├── prediction/
│   ├── scam_model.py            # Train/load/predict logic, 4 candidate models
│   └── train.py                 # CLI training entry point
│
├── database/
│   └── db.py                    # SQLite schema + CRUD helpers
│
└── utils/
    └── helpers.py                # Verdict thresholds, PDF/text extraction
```

---

## 4. Setup & Running

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Train the model (synthetic dev data by default)
python prediction/train.py

# Launch the dashboard
streamlit run app.py
```

Then open the **Check a Job Ad** tab, paste or upload a posting, and click
**Analyze**.

---

## 5. Methodology (for your FYP report)

1. **Rule-Based Feature Extraction** — a lexicon of regex patterns
   flags known scam tactics: urgency/pressure language, upfront
   payment/fee requests, "too good to be true" phrasing (no experience
   needed, unlimited earnings), vague/high-risk role categories
   (reshipping, mystery shopper), requests for sensitive personal
   information, free-email-domain contact addresses, missing company
   name, unusually short descriptions, and excessive
   capitalization/exclamation marks. Each fired flag becomes a
   human-readable reason shown to the user.
2. **TF-IDF Text Vectorization** — captures general wording patterns
   the fixed lexicon might miss (unigrams + bigrams, top 800 terms).
3. **Combined Feature Matrix** — the sparse TF-IDF matrix is
   horizontally stacked with the scaled structured feature vector, so
   the classifier sees both signal types at once.
4. **Model Comparison** — Logistic Regression, Random Forest, XGBoost,
   and LightGBM are trained and compared on accuracy, precision,
   recall, F1-score, ROC-AUC, and a confusion matrix; the best by
   F1-score is selected and persisted automatically.
5. **Scoring & Explanation** — the classifier's predicted probability
   for the "scam" class becomes the 0–100% score. The verdict bands
   (`<35%` Likely Legitimate, `35–65%` Uncertain, `>65%` Likely Scam) are
   a starting point — tune them against real labeled data. The reasons
   list comes directly from which rule-based flags fired for that
   specific posting, so the explanation is always grounded in something
   concrete rather than an opaque model score.

### Known limitations (state these explicitly in your report)
- The rule-based lexicon is in English and tuned for common
  English-language scam phrasing; postings in Urdu or mixed
  Urdu/English will need an extended lexicon — a good stretch feature
  if your dataset includes local Pakistani job-scam text.
- The synthetic dataset's scam/legit templates are still more
  stylistically consistent than real-world postings, even with the
  added label noise and borderline examples — real EMSCAD data will
  produce a more representative accuracy figure.
- Verdict probability bands (35% / 65%) are placeholders — pick final
  thresholds using a precision/recall trade-off analysis on your real
  labeled test set (e.g. optimize for recall on the "Scam" class, since
  missing a real scam is costlier than a false alarm).

---

## 6. Future Improvements

- Extend the lexicon to Urdu/Roman-Urdu scam phrasing.
- Add a company-verification step (e.g. checking if the company name
  resolves to a real, indexed business/website).
- Named-entity extraction to auto-fill company name/email from pasted
  text instead of requiring manual entry.
- Browser extension / API endpoint so this can screen postings directly
  on job boards rather than requiring copy-paste.
- Active-learning loop: let users flag mispredictions from the History
  tab and periodically retrain on that feedback.

---

## 7. Demo Workflow

1. Open the **Model Performance** tab — walk through accuracy/F1/ROC-AUC
   and the confusion matrix, and explain model selection.
2. Switch to **Check a Job Ad** — paste one obviously scammy example and
   one obviously legitimate example (hand-write your own, not from the
   training templates, to show genuine generalization).
3. Point out the gauge, verdict banner, and the specific reasons listed
   for each — this is the "explainability" component examiners will
   ask about.
4. Switch to **History** — show the logged checks and the verdict/probability
   distribution charts.
5. Close with the dataset limitation (Section 1) and your plan to
   retrain on the real EMSCAD dataset before final submission.
