import os
import re
import sqlite3

import pandas as pd

from utils import clean_text, map_category

DATA_FILE = "complaints_archive.csv"
DB_FILE = "complaints.db"
SAMPLE_SIZE = 50_000
MAX_LATE = 10_000
ON_TIME_FRACTION = 1.0

COLUMNS = {
    "Date received": "date_received",
    "Product": "product",
    "Issue": "issue",
    "Company": "company",
    "State": "state",
    "Consumer complaint narrative": "narrative",
    "Company response to consumer": "company_response",
    "Timely response?": "timely",
}


def check_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"{DATA_FILE} not found. Put the CFPB archive CSV in this folder "
            f"and name it {DATA_FILE}.")
    print("Dataset ready.")


def normalize(name):
    # "Timely response?" and "timely_response" both become "timelyresponse"
    return re.sub(r"[^a-z]", "", str(name).lower())


def find_columns():
    header = pd.read_csv(DATA_FILE, nrows=0).columns
    mapping = {}
    for wanted, short in COLUMNS.items():
        match = next((c for c in header if normalize(c) == normalize(wanted)), None)
        if match is None and short == "narrative":
            match = next((c for c in header if "narrative" in c.lower()), None)
        if match is None:
            raise ValueError(f"Column not found: {wanted}\nAvailable columns: {list(header)}")
        mapping[match] = short
    print("Using columns:", mapping)
    return mapping


def load_sample():
    # Read in chunks. Keep all late complaints, undersample on-time ones (only ~2-3% are late).
    mapping = find_columns()
    chunks = []
    for chunk in pd.read_csv(DATA_FILE, usecols=list(mapping),
                             chunksize=200_000, low_memory=False):
        chunk = chunk.rename(columns=mapping).dropna(subset=["narrative"])
        late = chunk[chunk["timely"] == "No"]
        on_time = chunk[chunk["timely"] == "Yes"].sample(
            frac=ON_TIME_FRACTION, random_state=42)
        chunks.append(pd.concat([late, on_time]))

    raw = pd.concat(chunks, ignore_index=True)

    late = raw[raw["timely"] == "No"]
    n_late = min(len(late), MAX_LATE)
    late = late.sample(n=n_late, random_state=42)

    on_time = raw[raw["timely"] == "Yes"]
    n_on_time = min(len(on_time), SAMPLE_SIZE - n_late)
    on_time = on_time.sample(n=n_on_time, random_state=42)

    return pd.concat([late, on_time]).sample(frac=1, random_state=42).reset_index(drop=True)


def prepare(df):
    df["category"] = df["product"].apply(map_category)
    df["clean_text"] = df["narrative"].apply(clean_text)
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df = df.dropna(subset=["date_received"])
    df["month"] = df["date_received"].dt.to_period("M").astype(str)
    df["is_late"] = (df["timely"] == "No").astype(int)
    df["narrative"] = df["narrative"].str[:1000]  # preview only, keeps DB small for GitHub
    return df[df["clean_text"].str.len() > 20]


def save_to_db(df):
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)

    cols = ["date_received", "month", "product", "category", "issue", "company",
            "state", "narrative", "clean_text", "company_response", "timely", "is_late"]

    conn = sqlite3.connect(DB_FILE)
    df[cols].to_sql("complaints", conn, index=False)
    conn.execute("CREATE INDEX idx_category ON complaints(category)")
    conn.execute("CREATE INDEX idx_month ON complaints(month)")
    conn.execute("CREATE INDEX idx_company ON complaints(company)")
    conn.commit()
    conn.close()


def main():
    check_data()
    print("Sampling complaints...")
    df = load_sample()
    print("Cleaning text...")
    df = prepare(df)
    save_to_db(df)

    print(f"\nSaved {len(df):,} complaints to {DB_FILE}")
    print(f"Late-response rate in sample: {df['is_late'].mean():.1%}")
    print("\nComplaints per category:")
    print(df["category"].value_counts())


if __name__ == "__main__":
    main()