"""Evaluate Task 1 on two test sets and save a confusion matrix.

EASY set: hand-written SMS, but shares vocabulary with training data (optimistic).
HARD set: unseen brands / phrasing (realistic worst case).
"""
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from categorizer import ExpenseCategorizer
from data import HARD_TEST_SET, TEST_SET

LABELS = ["Food", "Groceries", "Entertainment", "Travel", "Shopping", "Bills", "Health", "Education", "Others", "Income"]


def score(c, data, name, verbose=False):
    truth, pred, flagged_wrong, confident_wrong = [], [], 0, []
    ml_ok = rule_ok = 0
    for text, y in data:
        r = c.categorize(text)
        truth.append(y)
        pred.append(r["category"])
        if r["category"] != y:
            if r["needs_review"]:
                flagged_wrong += 1
            else:
                confident_wrong.append((text, y, r["category"], r["confidence"]))
            if verbose:
                print(f"   miss: {text!r} expected {y}, got {r['category']} (conf {r['confidence']}, review={r['needs_review']})")
        rule_cat, _ = c.rule_match(text)
        rule_ok += (rule_cat or "Others") == y or y == "Income"
        ml_ok += (c.ml_predict(text)[0] == y) or y == "Income"
    n = len(data)
    acc = sum(t == p for t, p in zip(truth, pred)) / n
    print(f"\n[{name}] n={n}")
    print(f"  Rules only : {rule_ok / n:.1%}")
    print(f"  ML only    : {ml_ok / n:.1%}")
    print(f"  Hybrid     : {acc:.1%}")
    print(f"  Wrong answers flagged 'needs review': {flagged_wrong} | confidently wrong: {len(confident_wrong)}")
    for item in confident_wrong:
        print("   confident miss:", item)
    return truth, pred


def run():
    c = ExpenseCategorizer(corrections_path=os.path.join(tempfile.gettempdir(), "_eval_corr.json")).fit()
    t1, p1 = score(c, TEST_SET, "EASY test set")
    t2, p2 = score(c, HARD_TEST_SET, "HARD test set (unseen brands)", verbose=True)

    cm = confusion_matrix(t1 + t2, p1 + p2, labels=LABELS)
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    ax.set_title("Finetray categorizer: confusion matrix (easy + hard sets)")
    plt.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    print("\nSaved confusion_matrix.png")


if __name__ == "__main__":
    run()
