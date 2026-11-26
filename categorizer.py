"""Task 1: Expense categorization (parser -> user corrections -> rules -> ML fallback)."""
import json
import os
import re
import tempfile

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from data import RULE_KEYWORDS, make_training_data

# ---------------- text helpers ----------------
CREDIT_RE = re.compile(r"\b(credited|received|refund(?:ed)?|deposited|salary|cashback|mila|aaye)\b", re.I)
AMOUNT_RES = [
    re.compile(r"(?:rs\.?|inr|₹|rupees?)\s*([\d,]+(?:\.\d{1,2})?)", re.I),
    re.compile(r"([\d,]+(?:\.\d{1,2})?)\s*(?:rs\b\.?|rupees?|rupaye|inr|₹|/-)", re.I),
]
ACCT_RE = re.compile(r"(?:a/c|acct|account|card)\s*(?:no\.?)?\s*(?:ending)?\s*[x*]*\d+", re.I)
REF_RE = re.compile(r"ref(?:erence)?\s*(?:no\.?)?\s*:?\s*\w+", re.I)
MERCHANT_PATTERNS = [
    r"UPI[-/]([A-Za-z0-9 .&]{2,30}?)(?:[-/@]|$)",
    r"\bVPA\s+([A-Za-z0-9.\-_]+)@",
    r"\b(?:trf to|transfer to|paid to|sent to|payment to|to|at|for|towards)\s+([A-Za-z][A-Za-z0-9&. ]{1,30}?)"
    r"(?=\s+(?:on|via|from|using|ref|upi|successful|is|was|has|\d)|[.,;(]|$)",
    r"^([A-Za-z][A-Za-z0-9&. ]{1,25}?)\s+(?:pe|par|ko|ka|ki|ke)\s",
    r"^([A-Za-z][A-Za-z0-9&. ]{1,25}?)\s+(?:rs|inr|₹)",
]
NOISE = set("""debited credited deducted spent paid sent payment successful rs inr upi a c ac acct xx ref no trf to for at
on from via by your of bank card txn transaction avl limit bal vpa ybl okaxis oksbi paytm ibl kharch hue hua pe ko ka ki
ke bheje bhara se diya diye kiya kiye done liye rupaye withdrawn towards is was has hdfc sbi icici axis kotak pnb
jan feb mar apr may jun jul aug sep oct nov dec""".split())


def normalize(text):
    text = text.lower().replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def clean_for_ml(text):
    """Keep only meaningful words (merchant / context) for the ML model."""
    t = ACCT_RE.sub(" ", text)
    t = REF_RE.sub(" ", t)
    t = re.sub(r"\S+@\S+", lambda m: m.group(0).split("@")[0].replace("-", " "), t)
    t = re.sub(r"[^a-zA-Z ]+", " ", t.lower())
    return " ".join(w for w in t.split() if w not in NOISE)


def extract_amount(text):
    t = REF_RE.sub(" ", ACCT_RE.sub(" ", text))
    for rx in AMOUNT_RES:
        m = rx.search(t)
        if m:
            return float(m.group(1).replace(",", ""))
    m = re.search(r"\b(\d{2,7})\b", re.sub(r"\S+@\S+", " ", t))  # Hinglish fallback: "pe 450 kharch"
    return float(m.group(1)) if m else None


def extract_merchant(text):
    for p in MERCHANT_PATTERNS:
        m = re.search(p, text, re.I)
        if m:
            name = m.group(1).split("@")[0].strip(" .-_")
            if name and name.lower() not in NOISE:
                return name.title()
    return None


DISPLAY_NAMES = {"youtube premium": "YouTube Premium", "dmart": "DMart", "kfc": "KFC", "ccd": "CCD", "irctc": "IRCTC",
                 "lic": "LIC", "bsnl": "BSNL", "pvr": "PVR", "inox": "INOX", "bigbasket": "BigBasket",
                 "bookmyshow": "BookMyShow", "makemytrip": "MakeMyTrip", "jiomart": "JioMart", "ixigo": "ixigo",
                 "dominos": "Domino's", "mcdonalds": "McDonald's", "d2h": "D2H", "hp petrol": "HP Petrol"}


# ---------------- main class ----------------
class ExpenseCategorizer:
    def __init__(self, corrections_path="corrections.json", review_threshold=0.5):
        self.corrections_path = corrections_path
        self.review_threshold = review_threshold
        self.corrections = {}
        if os.path.exists(corrections_path):
            with open(corrections_path) as f:
                self.corrections = json.load(f)
        self._kw = [(normalize(k), cat, k) for cat, kws in RULE_KEYWORDS.items() for k in kws]
        self.model = None

    # ----- ML -----
    def fit(self, texts=None, labels=None):
        if texts is None:
            texts, labels = make_training_data()
        self.model = Pipeline([
            ("tfidf", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), preprocessor=clean_for_ml)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), preprocessor=clean_for_ml)),
            ])),
            ("clf", LogisticRegression(C=10, max_iter=2000)),
        ])
        self.model.fit(texts, labels)
        return self

    def ml_predict(self, text):
        if not clean_for_ml(text):
            return "Others", 0.0
        proba = self.model.predict_proba([text])[0]
        i = proba.argmax()
        return str(self.model.classes_[i]), float(proba[i])

    # ----- rules -----
    def rule_match(self, text):
        norm = normalize(text)
        padded, compact = f" {norm} ", norm.replace(" ", "")
        best = None  # (score, category, keyword)
        for k, cat, raw in self._kw:
            kc = k.replace(" ", "")
            if f" {k} " in padded:
                score = len(kc) + 0.5
            elif len(kc) >= 5 and kc in compact:
                score = len(kc)
            else:
                continue
            if best is None or score > best[0]:
                best = (score, cat, raw)
        return (best[1], best[2]) if best else (None, None)

    # ----- parsing -----
    def parse(self, sms):
        is_credit = bool(CREDIT_RE.search(sms)) and "debited" not in sms.lower()
        return {"amount": extract_amount(sms), "type": "credit" if is_credit else "debit"}

    # ----- public API -----
    def categorize(self, sms):
        out = self.parse(sms)
        cat, kw = self.rule_match(sms)
        pretty = (lambda k: DISPLAY_NAMES.get(k, k.title()))
        merchant = pretty(kw) if kw and cat != "Bills" else extract_merchant(sms) or (pretty(kw) if kw else None)
        out["merchant"] = merchant
        key = normalize(merchant) if merchant else clean_for_ml(sms)

        if out["type"] == "credit":
            return {**out, "category": "Income", "confidence": 0.9, "method": "rule:credit", "needs_review": False}
        if key in self.corrections:
            return {**out, "category": self.corrections[key], "confidence": 1.0,
                    "method": "user_correction", "needs_review": False}
        if cat:
            return {**out, "category": cat, "confidence": 0.95, "method": f"rule:{kw}", "needs_review": False}
        if self.model is None:
            self.fit()
        cat, conf = self.ml_predict(sms)
        review = conf < self.review_threshold
        return {**out, "category": "Others" if review else cat, "confidence": round(conf, 2),
                "method": "ml", "needs_review": review}

    def correct(self, sms, category):
        """User fixes a category -> remembered for that merchant next time."""
        res = self.categorize(sms)
        key = normalize(res["merchant"]) if res["merchant"] else clean_for_ml(sms)
        self.corrections[key] = category
        with open(self.corrections_path, "w") as f:
            json.dump(self.corrections, f, indent=2)
        return key


if __name__ == "__main__":
    c = ExpenseCategorizer(corrections_path=os.path.join(tempfile.gettempdir(), "_demo_corrections.json")).fit()
    for s in ["Rs.450 debited for Swiggy", "Netflix Rs.649 deducted",
              "UPI-ZOMATO-zomato@hdfcbank Rs.289 debited from A/c XX4521", "Swiggy pe 450 kharch hue",
              "Rs.1200 bijli bill bhara", "Rs.300 paid to Priya Sharma via UPI"]:
        print(s, "->", c.categorize(s))

