🔗Colab notebook: https://colab.research.google.com/drive/1tDo0dgvGZTZCuO0T6l1J-nRKV9HlQ6uJ?usp=sharing
# Finetray AI: Expense Categorization, Subscription Detection & Smart Insights

Small AI feature for Finetray (expense & subscription tracker). Pure Python, runs in Colab or locally.

```
SMS text ─► Parser ─► User corrections ─► Brand rules ─► TF-IDF + LogReg (fallback) ─► category + confidence
(amount, debit/credit, merchant)  (remembered)   (fast, 95%)     (typos, Hinglish, unseen words)    └ low conf ⇒ "needs review"
```

## How it works

**Task 1: Categorization (hybrid).**
1. *Parser:* regex pulls the amount (`Rs.450`, `INR 1,200.50`, `₹`, Hinglish `450 kharch`), debit vs credit, and the merchant from messy formats like `UPI-SWIGGY-9876@ybl`. Account numbers and reference numbers are stripped first so they are never mistaken for amounts.
2. *Rules:* ~120 Indian brands and strong words (swiggy, irctc, bijli, kiraya...) matched with word boundaries; longest match wins (`Swiggy Instamart` → Groceries, not Food).
3. *ML fallback:* TF-IDF (word 1-2 grams + character 2-5 grams) → Logistic Regression, trained on ~800 synthetic SMS in 14 real bank/UPI/Hinglish templates, with typo augmentation (`swigy`). Character n-grams give typo tolerance.
4. *Confidence gate:* if the model is under 50% sure, the SMS is labelled **Others + "needs review"** instead of guessing. The user's correction is saved and used next time (`corrections.json`).
Credits (salary, refunds) → **Income**.

**Task 2: Subscription detection.** Group payments by merchant (3+ needed). Compute gaps between dates. A merchant is a subscription only if the median gap fits a cycle (weekly 7, monthly 30, quarterly 91, yearly 365 days), *every* gap stays within tolerance, and the amount varies under 10%. Next due date = last paid + 1 cycle (calendar-month aware). Also gives confidence, monthly cost, and a "possibly cancelled" flag. Swiggy (7 orders, irregular) is correctly rejected, with the reason shown.

**Task 3: Smart insights.** Numbers are computed from data and slotted into templates, so insights are never hallucinated. Month comparison uses the *same days* of each month (Nov 1-26 vs Oct 1-26) so a partial month isn't misleading. Insights are ranked by rupee impact: category spike (with the merchant driving it), subscription bundle + yearly-plan saving estimate, unused subscriptions (cancel advice), upcoming payments, top merchant.

## Results (`python evaluate.py`)
| Test set | Rules only | ML only | **Hybrid** |
|---|---|---|---|
| Easy (43 SMS, shares vocabulary with training) | 74.4% | 100% | **100%** |
| Hard (23 SMS, unseen brands) | 21.7% | 65.2% | **73.9%** |

On the hard set all 6 misses were brands the model has never seen (Wow Momo, Licious, Audible...), and **every one was flagged "needs review" rather than confidently wrong**; the correction loop fixes them for next time. The easy set is optimistic and is shown for transparency. Confusion matrix: `confusion_matrix.png`.

## Limitations (honest)
- Training data is synthetic; real bank SMS would improve it. An unseen brand with no context word cannot be categorized without a correction or a bigger brand list.
- "Unused" uses dummy usage data; the real app would use app-open / check-in data.
- Yearly-plan saving (15%) is an estimate; real discounts vary by provider.
- Next steps: sentence-embedding / BERT comparison, real SMS dataset, price-hike detection on subscriptions.

## Run
```
pip install -r requirements.txt
python categorizer.py     # Task 1 demo
python subscriptions.py   # Task 2
python insights.py        # Task 3
python evaluate.py        # accuracy + confusion matrix
streamlit run app.py      # web UI
```

## Future work

- Per-user corrections storage.
- Automated tests.
- Calibrated rule confidence.
- Real anonymized SMS data.
- Live deployment.

## Screenshots

### Expense Categorization
![Expense Categorization](screenshots/categorization.png)

### Subscription Detection
![Subscription Detection](screenshots/subscriptions.png)

### Smart Insights
![Smart Insights](screenshots/insights.png)
