"""Task 3: smart insights. Numbers are computed from data; text is template-based, so it is always accurate."""
import os
import tempfile
from datetime import date

import pandas as pd
from dateutil.relativedelta import relativedelta

from categorizer import ExpenseCategorizer, normalize
from subscriptions import detect_subscriptions, to_dataframe

UNUSED_AFTER_DAYS = 30
YEARLY_PLAN_DISCOUNT = 0.15  # typical yearly-plan saving; an estimate, varies by provider
SPIKE_MIN_PCT = 20           # only report category changes of 20%+
SPIKE_MIN_BASE = 500         # ignore tiny categories


def inr(x):
    """Format with Indian digit grouping: 1234567 -> Rs. 12,34,567"""
    s = f"{round(x):d}"
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return f"Rs. {s}"


def month_windows(today):
    """Same-days comparison: 1st..today of this month vs 1st..same day of last month."""
    this_start = today.replace(day=1)
    last_start = this_start - relativedelta(months=1)
    last_end = min(last_start + relativedelta(days=today.day - 1), this_start - relativedelta(days=1))
    return (this_start, today), (last_start, last_end)


def _between(df, start, end):
    return df[(df["date"] >= start) & (df["date"] <= end)]


def category_summary(df, today):
    (ts, te), (ls, le) = month_windows(today)
    cur = _between(df, ts, te).groupby("category")["amount"].sum()
    prev = _between(df, ls, le).groupby("category")["amount"].sum()
    out = pd.concat([prev.rename("last_month"), cur.rename("this_month")], axis=1).fillna(0)
    out["change_pct"] = ((out["this_month"] - out["last_month"]) / out["last_month"].where(out["last_month"] > 0) * 100).round(0)
    return out.sort_values("this_month", ascending=False)


# ------------- individual insight generators -------------
def spike_insights(df, today):
    (ts, te), (ls, le) = month_windows(today)
    summ = category_summary(df, today)
    cur_df, prev_df = _between(df, ts, te), _between(df, ls, le)
    out = []
    for cat, r in summ.iterrows():
        if r["last_month"] < SPIKE_MIN_BASE or pd.isna(r["change_pct"]) or abs(r["change_pct"]) < SPIKE_MIN_PCT:
            continue
        more = r["change_pct"] > 0
        cm = cur_df[cur_df.category == cat].groupby("merchant")["amount"].sum()
        pm = prev_df[prev_df.category == cat].groupby("merchant")["amount"].sum()
        delta = cm.sub(pm, fill_value=0).sort_values(ascending=more)
        driver = ""
        if len(delta) and abs(delta.iloc[-1 if more else 0]) > 0:
            m = delta.index[-1 if more else 0]
            driver = f" Biggest {'jump' if more else 'drop'}: {m} ({'+' if more else '-'}{inr(abs(delta[m]))})."
        out.append({
            "type": "spike", "icon": "📈" if more else "📉",
            "title": f"{cat} spending {'up' if more else 'down'} {abs(r['change_pct']):.0f}%",
            "text": f"You spent {abs(r['change_pct']):.0f}% {'more' if more else 'less'} on {cat} this month "
                    f"({inr(r['this_month'])} vs {inr(r['last_month'])} in the same days last month).{driver}",
            "priority": abs(r["this_month"] - r["last_month"]),
        })
    return out


def unused_insights(subs):
    rows = []
    for _, s in subs.iterrows():
        days = USAGE.get(normalize(s["merchant"]))
        if days is not None and days >= UNUSED_AFTER_DAYS:
            rows.append((s["merchant"], days, s["monthly_cost"]))
    if not rows:
        return []
    monthly = sum(r[2] for r in rows)
    names = ", ".join(f"{n} (unused {d} days)" for n, d, _ in rows)
    k = len(rows)
    return [{
        "type": "unused", "icon": "🗑️",
        "title": f"{k} unused subscription{'s' if k > 1 else ''}",
        "text": f"You have {k} unused subscription{'s' if k > 1 else ''}: {names}. "
                f"Cancelling {'them' if k > 1 else 'it'} saves {inr(monthly)}/month ({inr(monthly * 12)}/year).",
        "priority": monthly * 12,
    }]


def bundle_insights(subs):
    ent = subs[(subs["category"] == "Entertainment")]
    ent = ent[~ent["merchant"].map(lambda m: (USAGE.get(normalize(m)) or 0) >= UNUSED_AFTER_DAYS)]  # unused -> cancel, not bundle
    if len(ent) < 2:
        return []
    monthly = ent["monthly_cost"].sum()
    saving = monthly * 12 * YEARLY_PLAN_DISCOUNT
    return [{
        "type": "bundle", "icon": "💡",
        "title": f"{' + '.join(ent['merchant'])} = {inr(monthly)}/month",
        "text": f"{' + '.join(ent['merchant'])} = {inr(monthly)}/month ({inr(monthly * 12)}/year). "
                f"Yearly plans typically save ~{YEARLY_PLAN_DISCOUNT:.0%}, so you could save about "
                f"{inr(saving)}/year (estimate; check each provider's yearly price).",
        "priority": saving,
    }]


def upcoming_insights(subs, window=7):
    due = subs[(subs["days_until"] >= 0) & (subs["days_until"] <= window)]
    if due.empty:
        return []
    items = ", ".join(f"{r.merchant} {inr(r.amount)} ({r.next_due:%d %b})" for r in due.itertuples())
    total = due["amount"].sum()
    return [{"type": "upcoming", "icon": "⏰", "title": f"{len(due)} payment(s) due in {window} days",
             "text": f"Coming up: {items}. Keep {inr(total)} ready.", "priority": total / 10}]


def top_merchant_insights(df, subs):
    sub_names = set(subs["merchant"].map(normalize))
    d = df[~df["merchant"].map(normalize).isin(sub_names)]
    if d.empty:
        return []
    g = d.groupby("merchant")["amount"].agg(["sum", "count", "mean"]).sort_values("sum", ascending=False)
    m, r = g.index[0], g.iloc[0]
    return [{"type": "top_merchant", "icon": "🏆", "title": f"Top spend: {m}",
             "text": f"{m} is your biggest non-subscription spend: {int(r['count'])} payments totalling "
                     f"{inr(r['sum'])} (avg {inr(r['mean'])} each).", "priority": r["sum"] / 20}]


# ------------- main entry -------------
USAGE = {}


def generate_insights(expenses, categorizer=None, today=None, usage=None):
    global USAGE
    USAGE = usage or {}
    categorizer = categorizer or ExpenseCategorizer(corrections_path=os.path.join(tempfile.gettempdir(), "_ins_corr.json")).fit()
    today = today or date.today()
    df = to_dataframe(expenses, categorizer)
    subs = detect_subscriptions(expenses, categorizer, today)
    everything = (spike_insights(df, today) + bundle_insights(subs) + unused_insights(subs)
                  + upcoming_insights(subs) + top_merchant_insights(df, subs))
    everything.sort(key=lambda i: -i["priority"])
    headline, seen = [], set()
    for i in everything:  # best insight of each of the 3 required kinds
        if i["type"] in ("spike", "bundle", "unused") and i["type"] not in seen:
            headline.append(i)
            seen.add(i["type"])
    extras = [i for i in everything if i not in headline]
    return {"headline": headline, "extras": extras}


if __name__ == "__main__":
    from data import DEMO_TODAY, EXPENSES, USAGE_DAYS
    res = generate_insights(EXPENSES, today=DEMO_TODAY, usage=USAGE_DAYS)
    print("=== TOP 3 INSIGHTS ===")
    for i in res["headline"]:
        print(f"{i['icon']} {i['text']}\n")
    print("=== MORE ===")
    for i in res["extras"]:
        print(f"{i['icon']} {i['text']}\n")
