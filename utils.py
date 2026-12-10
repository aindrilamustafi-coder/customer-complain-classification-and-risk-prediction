import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    """Remove CFPB privacy masks (XXXX), numbers, punctuation and stopwords."""
    text = re.sub(r"\bx{2,}\b", " ", str(text), flags=re.IGNORECASE)
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(w for w in text.split() if w not in STOPWORDS and len(w) > 2)


def map_category(product):
    """Merge CFPB product names (renamed over the years) into clean categories."""
    p = str(product).lower()
    if "credit reporting" in p:
        return "Credit reporting"
    if "debt collection" in p:
        return "Debt collection"
    if "mortgage" in p:
        return "Mortgage"
    if "credit card" in p or "prepaid" in p:
        return "Credit / prepaid card"
    if "checking" in p or "savings" in p or "bank account" in p:
        return "Bank account"
    if "loan" in p or "lease" in p:
        return "Loans"
    if "money transfer" in p or "virtual currency" in p:
        return "Money transfer"
    return "Other"