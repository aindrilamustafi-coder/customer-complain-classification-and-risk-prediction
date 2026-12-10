# 📨 ComplaintIQ – Customer Complaint Classification & Risk Prediction

An NLP + Machine Learning system that reads customer complaints, classifies them
into categories, predicts the risk of a late company response, and finds similar
past complaints — with an interactive Streamlit app and a SQL-backed dashboard.

🔗 **Live demo:** _add your Streamlit link here_

## Features
- **Complaint classification** — predicts the product category (credit reporting,
  debt collection, credit card, bank account, mortgage, loans, money transfer)
- **Late-response risk prediction** — scores each complaint Low / Medium / High
  using the complaint text, category and company
- **Similar complaint search** — finds the most similar past complaints within
  the same category using TF-IDF cosine similarity
- **Dashboard** — complaint volume, late-response rates and monthly trends,
  powered by SQL queries on a SQLite database

## Data
Real complaints from the **CFPB (US Consumer Financial Protection Bureau)**.
In August 2026 the CFPB stopped publishing complaint text in its live database,
so this project uses the official **CFPB Narratives Archive** (May 2021 – Oct 2022).

## Approach
- Read the large CSV in chunks and kept only complaints with text
- Only a small share of complaints get a late response, so on-time complaints
  were undersampled to give the risk model enough late examples
- Merged product names (renamed by the CFPB over the years) into clean categories
- Removed CFPB privacy masks (XXXX), numbers, punctuation and stopwords
- Compared Naive Bayes vs Logistic Regression for classification
- Compared a text-only risk model vs one adding category and company features
- Found that late responses are concentrated in a few companies, so company
  is a strong risk signal

## Results
| Model | Metric | Score |
|---|---|---|
| Category classifier | Accuracy | _fill in_ |
| Category classifier | Macro F1 | _fill in_ |
| Risk model | ROC-AUC | _fill in_ |
| Risk model | Late complaints caught in top 10% | _fill in_ |

## Tech Stack
Python · Pandas · Scikit-learn · TF-IDF · Logistic Regression · SQLite · Streamlit

## Project Structure
    utils.py            text cleaning and category mapping
    data_prep.py        loads, samples, cleans data and saves to SQLite
    train_category.py   trains and evaluates the category model
    train_risk.py       trains and evaluates the risk model
    predict.py          predicts category and risk for new complaints
    app.py              Streamlit app (analysis + dashboard)

## Run Locally
    pip install -r requirements.txt
    python data_prep.py
    python train_category.py
    python train_risk.py
    streamlit run app.py

Download a CSV from the CFPB Narratives Archive, rename it to
`complaints_archive.csv`, and place it in the project folder before running.

## Future Improvements
- REST API with FastAPI and Docker packaging
- Fine-tuned transformer model (e.g. DistilBERT)
- Feedback loop so support agents can correct predictions