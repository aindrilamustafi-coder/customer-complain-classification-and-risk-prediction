import joblib
import pandas as pd

from utils import clean_text

OTHER_COMPANY = "Other / not listed"

category_model = joblib.load("models/category_model.joblib")
risk_model = joblib.load("models/risk_model.joblib")


def risk_level(p):
    if p >= 0.6:
        return "High"
    if p >= 0.35:
        return "Medium"
    return "Low"


def predict_complaint(text, company=OTHER_COMPANY):
    cleaned = clean_text(text)
    if len(cleaned) < 10:
        raise ValueError("Complaint text is too short to analyze.")

    category = category_model.predict([cleaned])[0]
    confidence = category_model.predict_proba([cleaned]).max()

    risk_input = pd.DataFrame({"clean_text": [cleaned],
                               "category": [category],
                               "company": [company]})
    risk = risk_model.predict_proba(risk_input)[0, 1]

    return {
        "category": category,
        "confidence": round(float(confidence), 3),
        "late_risk": round(float(risk), 3),
        "risk_level": risk_level(risk),
    }


if __name__ == "__main__":
    examples = [
        ("Someone used my credit card without permission and the bank refuses "
         "to refund the unauthorized charges.", OTHER_COMPANY),
        ("A debt collector keeps calling me every day about a debt I already paid "
         "and threatened to sue me.", OTHER_COMPANY),
        ("My credit report shows an account that does not belong to me and the "
         "bureau has not corrected it after my dispute.", "EQUIFAX, INC."),
    ]

    for text, company in examples:
        print(f"\nComplaint: {text[:80]}...")
        print(f"Company:   {company}")
        print(predict_complaint(text, company))

    print("\nType your own complaint (or press Enter to quit):")
    while True:
        user_text = input("> ").strip()
        if not user_text:
            break
        try:
            print(predict_complaint(user_text))
        except ValueError as e:
            print(e)