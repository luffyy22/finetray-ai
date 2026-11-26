"""Finetray AI demo UI. Run with:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from categorizer import ExpenseCategorizer
from data import DEMO_TODAY, EXPENSES, RULE_KEYWORDS, TEST_SET, TRANSACTIONS, USAGE_DAYS
from insights import category_summary, generate_insights, inr
from subscriptions import detect_subscriptions, to_dataframe

st.set_page_config(page_title="Finetray AI", page_icon="💸", layout="wide")


@st.cache_resource
def get_categorizer():
    return ExpenseCategorizer(corrections_path="corrections.json").fit()


cat = get_categorizer()
CATEGORIES = list(RULE_KEYWORDS) + ["Others", "Income"]

st.title("💸 Finetray AI")
st.caption("Smart expense categorization, subscription detection and insights (demo by Lazybach candidate)")

tab1, tab2, tab3 = st.tabs(["🏷️ Categorize SMS", "🔁 Subscriptions", "💡 Smart Insights"])

# ---------------- Tab 1 ----------------
with tab1:
    st.subheader("Paste a bank / UPI SMS")
    examples = [t for t, _ in TEST_SET]
    pick = st.selectbox("Try an example (English or Hinglish)", ["(type your own)"] + examples)
    sms = st.text_area("SMS text", value="" if pick == "(type your own)" else pick,
                       placeholder="Rs.450 debited for Swiggy")
    if sms.strip():
        r = cat.categorize(sms)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Amount", inr(r["amount"]) if r["amount"] is not None else "?")
        c2.metric("Category", r["category"])
        c3.metric("Confidence", f"{r['confidence']:.0%}")
        c4.metric("Merchant", r["merchant"] or "?")
        st.caption(f"Type: {r['type']}  |  Method: {r['method']}")
        if r["needs_review"]:
            st.warning("Low confidence, please confirm the category below.")
        with st.expander("Wrong category? Teach Finetray"):
            fix = st.selectbox("Correct category", CATEGORIES, index=CATEGORIES.index(r["category"])
                               if r["category"] in CATEGORIES else 0)
            if st.button("Save correction"):
                key = cat.correct(sms, fix)
                st.success(f"Saved. '{key}' will now be categorized as {fix}.")

    with st.expander("See all test SMS categorized"):
        rows = []
        for t, truth in TEST_SET:
            p = cat.categorize(t)
            rows.append({"SMS": t, "Predicted": p["category"], "Expected": truth,
                         "Confidence": p["confidence"], "Method": p["method"].split(":")[0]})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ---------------- Tab 2 ----------------
with tab2:
    st.subheader("Recurring subscriptions")
    up = st.file_uploader("Optional: upload your own CSV with columns date (YYYY-MM-DD), sms", type="csv")
    txns = TRANSACTIONS
    if up is not None:
        try:
            uploaded_df = pd.read_csv(up)
            if not {"date", "sms"}.issubset(uploaded_df.columns):
                st.error("CSV must contain 'date' and 'sms' columns.")
            elif uploaded_df.empty:
                st.error("Your CSV is empty. Please upload a file with transactions.")
            else:
                txns = uploaded_df.to_dict("records")
        except pd.errors.EmptyDataError:
            st.error("Your CSV is empty. Please upload a file with transactions.")
    subs = detect_subscriptions(txns, cat, today=DEMO_TODAY)
    if subs.empty:
        st.info("No recurring payments found.")
    else:
        m1, m2 = st.columns(2)
        m1.metric("Subscriptions found", len(subs))
        m2.metric("Monthly total", inr(subs["monthly_cost"].sum()))
        view = subs.copy()
        view["amount"] = view["amount"].map(inr)
        view["monthly_cost"] = view["monthly_cost"].map(inr)
        st.dataframe(view, use_container_width=True)
    with st.expander("Why other merchants were NOT flagged"):
        allr = detect_subscriptions(txns, cat, today=DEMO_TODAY, return_all=True)
        st.dataframe(allr[~allr["is_subscription"]][["merchant", "occurrences", "reason"]],
                     use_container_width=True)

# ---------------- Tab 3 ----------------
with tab3:
    st.subheader("Your top insights")
    insight_expenses = txns if up is not None and txns is not TRANSACTIONS else EXPENSES
    res = generate_insights(insight_expenses, cat, today=DEMO_TODAY, usage=USAGE_DAYS)
    for i in res["headline"]:
        st.success(f"{i['icon']}  {i['text']}")
    if res["extras"]:
        with st.expander("More insights"):
            for i in res["extras"]:
                st.info(f"{i['icon']}  {i['text']}")
    st.subheader("This month vs last month (same days)")
    summ = category_summary(to_dataframe(insight_expenses, cat), DEMO_TODAY)
    st.bar_chart(summ[["last_month", "this_month"]])
