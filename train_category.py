import os
import sqlite3

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

os.makedirs("models", exist_ok=True)

conn = sqlite3.connect("complaints.db")
df = pd.read_sql("SELECT clean_text, category FROM complaints", conn)
conn.close()

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["category"],
    test_size=0.2, stratify=df["category"], random_state=42)


def make_tfidf():
    return TfidfVectorizer(max_features=30_000, ngram_range=(1, 2),
                           min_df=3, sublinear_tf=True)


candidates = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
}

results = {}
for name, clf in candidates.items():
    pipe = Pipeline([("tfidf", make_tfidf()), ("clf", clf)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    macro_f1 = f1_score(y_test, preds, average="macro")
    results[name] = (pipe, macro_f1)
    print(f"{name}: accuracy={accuracy_score(y_test, preds):.3f}  macro F1={macro_f1:.3f}")

best_name = max(results, key=lambda n: results[n][1])
best_model = results[best_name][0]

report = classification_report(y_test, best_model.predict(X_test))
print(f"\nBest model: {best_name}\n")
print(report)

joblib.dump(best_model, "models/category_model.joblib")
with open("models/category_report.txt", "w") as f:
    f.write(f"Best model: {best_name}\n\n{report}")
print("Saved models/category_model.joblib")