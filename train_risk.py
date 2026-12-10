import os
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

os.makedirs("models", exist_ok=True)

conn = sqlite3.connect("complaints.db")
df = pd.read_sql("SELECT clean_text, category, company, is_late FROM complaints", conn)
conn.close()

X = df[["clean_text", "category", "company"]]
y = df["is_late"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)


def make_tfidf():
    return TfidfVectorizer(max_features=20_000, ngram_range=(1, 2),
                           min_df=3, sublinear_tf=True)


def top_k_capture(y_true, proba, k=0.10):
    """Share of all late complaints found by reviewing only the top k% riskiest."""
    n = int(len(proba) * k)
    top_idx = np.argsort(proba)[::-1][:n]
    return np.asarray(y_true)[top_idx].sum() / np.asarray(y_true).sum()


# Model A: complaint text only
text_only = Pipeline([
    ("features", ColumnTransformer([("text", make_tfidf(), "clean_text")])),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# Model B: text + category + company
full = Pipeline([
    ("features", ColumnTransformer([
        ("text", make_tfidf(), "clean_text"),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["category"]),
        ("company", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=20), ["company"]),
    ])),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

lines = []
models = {"Text only": text_only, "Text + category + company": full}
scores = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)
    cap = top_k_capture(y_test, proba)
    scores[name] = roc
    line = (f"{name}: ROC-AUC={roc:.3f}  PR-AUC={pr:.3f}  "
            f"late complaints caught in top 10% = {cap:.1%}")
    lines.append(line)
    print(line)

best_name = max(scores, key=scores.get)
best_model = models[best_name]
report = classification_report(y_test, best_model.predict(X_test),
                               target_names=["On time", "Late"])
print(f"\nBest model: {best_name}\n")
print(report)

joblib.dump(best_model, "models/risk_model.joblib")
with open("models/risk_report.txt", "w") as f:
    f.write("\n".join(lines) + f"\n\nBest model: {best_name}\n\n{report}")
print("Saved models/risk_model.joblib")