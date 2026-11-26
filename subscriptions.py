"""Task 2: detect recurring subscriptions and predict the next payment date."""
import os
import statistics
import tempfile
from datetime import date, timedelta

import pandas as pd
from dateutil.relativedelta import relativedelta

from categorizer import ExpenseCategorizer, normalize

# frequency name -> (expected gap in days, allowed deviation in days, months per cycle)
FREQUENCIES = {
    "weekly": (7, 2, None),
    "monthly": (30, 5, 1),
    "quarterly": (91, 8, 3),
    "yearly": (365, 15, 12),
}
AMOUNT_TOLERANCE = 0.10  # amounts within 10% of the median count as "same"
MIN_OCCURRENCES = 3


def to_dataframe(transactions, categorizer):
    """Parse each SMS into date, merchant, amount, category."""
    rows = []
    for t in transactions:
        r = categorizer.categorize(t["sms"])
        if r["type"] != "debit" or r["amount"] is None or not r["merchant"]:
            continue
        rows.append({"date": pd.to_datetime(t["date"]).date(), "merchant": r["merchant"],
                     "amount": r["amount"], "category": r["category"]})
    return pd.DataFrame(rows)


def _classify_gap(median_gap):
    for name, (gap, tol, _) in FREQUENCIES.items():
        if abs(median_gap - gap) <= tol:
            return name
    return None


def _monthly_cost(amount, freq):
    return round(amount * {"weekly": 52 / 12, "monthly": 1, "quarterly": 1 / 3, "yearly": 1 / 12}[freq], 2)


def detect_subscriptions(transactions, categorizer=None, today=None, return_all=False):
    categorizer = categorizer or ExpenseCategorizer(corrections_path=os.path.join(tempfile.gettempdir(), "_sub_corr.json")).fit()
    today = today or date.today()
    df = to_dataframe(transactions, categorizer)
    results = []
    for merchant, g in df.groupby(df["merchant"].map(normalize)):
        g = g.sort_values("date")
        name, cat = g["merchant"].iloc[0], g["category"].iloc[-1]
        dates, amounts = list(g["date"]), list(g["amount"])
        base = {"merchant": name, "category": cat, "occurrences": len(g), "is_subscription": False}
        if len(g) < MIN_OCCURRENCES:
            results.append({**base, "reason": f"only {len(g)} payment(s), need {MIN_OCCURRENCES}+"})
            continue
        gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
        median_gap = statistics.median(gaps)
        freq = _classify_gap(median_gap)
        med_amt = statistics.median(amounts)
        spread = (max(amounts) - min(amounts)) / med_amt
        if freq is None:
            results.append({**base, "reason": f"gaps {gaps} days don't fit a regular cycle"})
            continue
        exp_gap, tol, months = FREQUENCIES[freq]
        max_dev = max(abs(x - exp_gap) for x in gaps)
        if max_dev > tol:
            results.append({**base, "reason": f"gaps {gaps} too irregular for {freq}"})
            continue
        if spread > AMOUNT_TOLERANCE:
            results.append({**base, "reason": f"amount varies {spread:.0%}, not a fixed charge"})
            continue
        last = dates[-1]
        next_due = last + relativedelta(months=months) if months else last + timedelta(days=round(median_gap))
        while next_due < today and (today - next_due).days < exp_gap * 2:  # only roll forward once or twice
            next_due += relativedelta(months=months) if months else timedelta(days=round(median_gap))
        days_since = (today - last).days
        status = "possibly cancelled" if days_since > exp_gap * 1.6 else "active"
        conf = 0.5 + 0.1 * min(len(g) - 2, 3) + 0.1 * (1 - max_dev / tol) + (0.1 if spread <= 0.01 else 0.05)
        results.append({**base, "is_subscription": True, "amount": med_amt, "frequency": freq,
                        "last_paid": last, "next_due": next_due, "days_until": (next_due - today).days,
                        "monthly_cost": _monthly_cost(med_amt, freq), "confidence": round(min(conf, 0.99), 2),
                        "status": status, "reason": "regular gaps + fixed amount"})
    out = pd.DataFrame(results)
    if return_all:
        return out
    subs = out[out["is_subscription"]].drop(columns=["is_subscription", "reason", "occurrences"], errors="ignore")
    return subs.sort_values("next_due").reset_index(drop=True)


if __name__ == "__main__":
    from data import DEMO_TODAY, TRANSACTIONS
    pd.set_option("display.width", 200)
    print("=== Subscriptions ===")
    print(detect_subscriptions(TRANSACTIONS, today=DEMO_TODAY).to_string())
    print("\n=== Rejected merchants (why) ===")
    allr = detect_subscriptions(TRANSACTIONS, today=DEMO_TODAY, return_all=True)
    print(allr[~allr["is_subscription"]][["merchant", "occurrences", "reason"]].to_string())
