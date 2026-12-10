import sqlite3

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from utils import clean_text

st.set_page_config(page_title="ComplaintIQ", page_icon="📨", layout="wide")
DB_FILE = "complaints.db"
OTHER_COMPANY = "Other / not listed"


@st.cache_resource
def load_models():
    return (joblib.load("models/category_model.joblib"),
            joblib.load("models/risk_model.joblib"))


@st.cache_data
def run_query(sql):
    conn = sqlite3.connect(DB_FILE)
    result = pd.read_sql(sql, conn)
    conn.close()
    return result


@st.cache_resource
def build_similarity_index(_texts):
    vec = TfidfVectorizer(max_features=30_000, min_df=3, sublinear_tf=True)
    return vec, vec.fit_transform(_texts)


def risk_level(p):
    if p >= 0.6:
        return "🔴 High"
    if p >= 0.35:
        return "🟠 Medium"
    return "🟢 Low"


def find_similar(cleaned, category, top_n=5):
    # Search only within the predicted category so results match the complaint type
    sims = linear_kernel(vectorizer.transform([cleaned]), matrix).ravel()
    same_category = (data["category"] == category).to_numpy()
    sims = np.where(same_category, sims, -1)
    top_idx = sims.argsort()[::-1][:top_n]
    return [(i, sims[i]) for i in top_idx if sims[i] > 0]


category_model, risk_model = load_models()
data = run_query("""SELECT narrative, clean_text, category, issue, company,
                           company_response, timely FROM complaints""")
vectorizer, matrix = build_similarity_index(data["clean_text"])
top_companies = run_query("""SELECT company FROM complaints GROUP BY company
                             ORDER BY COUNT(*) DESC LIMIT 50""")["company"].tolist()

st.title("📨 ComplaintIQ")
st.caption("Classifies customer complaints, predicts late-response risk, "
           "and finds similar past cases.")

tab_analyze, tab_dashboard = st.tabs(["Analyze a complaint", "Dashboard"])

# ---------------- Analyze tab ----------------
with tab_analyze:
    text = st.text_area("Complaint text", height=180,
                        placeholder="e.g. I was charged twice for the same transaction "
                                    "and the bank has not refunded me...")
    company = st.selectbox("Company", [OTHER_COMPANY] + top_companies)

    if st.button("Analyze", type="primary"):
        cleaned = clean_text(text)
        if len(cleaned) < 10:
            st.warning("Please enter a longer complaint (at least one full sentence).")
        else:
            category = category_model.predict([cleaned])[0]
            confidence = category_model.predict_proba([cleaned]).max()

            risk_input = pd.DataFrame({"clean_text": [cleaned],
                                       "category": [category],
                                       "company": [company]})
            risk = risk_model.predict_proba(risk_input)[0, 1]

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted category", category)
            c2.metric("Confidence", f"{confidence:.0%}")
            c3.metric("Late-response risk", risk_level(risk))
            c3.caption(f"Probability of late response: {risk:.0%}")

            if confidence < 0.5:
                st.info("The model is not very confident about this category. "
                        "Adding more detail to the complaint may help.")

            st.subheader(f"Most similar past complaints in “{category}”")
            similar = find_similar(cleaned, category)
            if not similar:
                st.write("No similar complaints found.")
            for idx, score in similar:
                row = data.iloc[idx]
                with st.expander(f"{row['issue']} · {row['company']} · "
                                 f"similarity {score:.2f}"):
                    st.write(f"**Company response:** {row['company_response']}  |  "
                             f"**Timely:** {row['timely']}")
                    st.write(row["narrative"])

# ---------------- Dashboard tab ----------------
with tab_dashboard:
    summary = run_query("SELECT COUNT(*) AS total, AVG(is_late) AS late FROM complaints")
    c1, c2 = st.columns(2)
    c1.metric("Complaints in sample", f"{int(summary['total'][0]):,}")
    c2.metric("Late-response rate (sample)", f"{summary['late'][0]:.1%}")
    st.caption("Late responses were oversampled for model training, so this rate "
               "is higher than in the real world.")

    left, right = st.columns(2)
    with left:
        st.subheader("Complaints by category")
        st.bar_chart(run_query("""SELECT category, COUNT(*) AS total FROM complaints
                                  GROUP BY category ORDER BY total DESC""")
                     .set_index("category"), horizontal=True)
    with right:
        st.subheader("Late-response rate by category (%)")
        st.bar_chart(run_query("""SELECT category, ROUND(AVG(is_late)*100, 1) AS late_pct
                                  FROM complaints GROUP BY category
                                  ORDER BY late_pct DESC""")
                     .set_index("category"), horizontal=True)

    st.subheader("Complaints per month")
    st.line_chart(run_query("""SELECT month, COUNT(*) AS total FROM complaints
                               GROUP BY month ORDER BY month""").set_index("month"))

    st.subheader("Top 10 companies by complaints")
    st.dataframe(run_query("""SELECT company, COUNT(*) AS complaints,
                                     ROUND(AVG(is_late)*100, 1) AS late_pct
                              FROM complaints GROUP BY company
                              ORDER BY complaints DESC LIMIT 10"""),
                 width="stretch", hide_index=True)
    st.caption("Late responses are concentrated in a few companies, so the company "
               "strongly influences the risk score.")