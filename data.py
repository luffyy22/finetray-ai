"""Finetray data: keyword rules, synthetic training SMS generator, hand-written test set."""
import random

# ---------- Rule layer: brands + a few unambiguous strong words (high precision) ----------
RULE_KEYWORDS = {
    "Food": ["swiggy", "zomato", "dominos", "mcdonalds", "kfc", "burger king", "pizza hut",
             "starbucks", "cafe coffee day", "ccd", "haldirams", "subway", "faasos", "box8",
             "eatsure", "hotel", "behrouz", "barbeque nation", "chaayos", "uber eats", "biryani"],
    "Groceries": ["bigbasket", "blinkit", "zepto", "dmart", "jiomart", "instamart",
                  "swiggy instamart", "grofers", "reliance fresh", "natures basket", "more supermarket"],
    "Entertainment": ["netflix", "spotify", "hotstar", "disney", "prime video", "amazon prime",
                      "youtube premium", "bookmyshow", "sonyliv", "zee5", "jiocinema", "gaana",
                      "apple music", "pvr", "inox", "steam", "playstation", "xbox"],
    "Travel": ["uber", "ola", "rapido", "irctc", "redbus", "makemytrip", "goibibo", "cleartrip",
               "indigo", "air india", "vistara", "spicejet", "ixigo", "yatra", "fastag",
               "metro", "indian oil", "bharat petroleum", "hp petrol"],
    "Shopping": ["amazon", "flipkart", "myntra", "ajio", "nykaa", "meesho", "snapdeal", "tata cliq",
                 "decathlon", "croma", "reliance digital", "lenskart", "zara", "pantaloons",
                 "westside", "ikea", "shoppers stop"],
    "Bills": ["airtel", "jio", "vodafone idea", "bsnl", "tata power", "adani electricity", "bescom",
              "electricity", "bijli", "broadband", "act fibernet", "hathway", "tata sky", "dish tv",
              "d2h", "lic", "hdfc life", "rent", "kiraya", "emi", "mahanagar gas", "indane",
              "postpaid", "insurance premium"],
    "Health": ["gym", "cult fit", "cultfit", "apollo", "pharmeasy", "netmeds", "1mg", "practo",
               "medplus", "metropolis", "dr lal pathlabs"],
    "Education": ["byjus", "unacademy", "udemy", "coursera", "upgrad", "vedantu"],
}

# ---------- Extra words only the ML model learns (generic context, Hinglish, typos) ----------
CONTEXT_WORDS = {
    "Food": ["restaurant", "cafe", "pizza", "burger", "dhaba", "bakery", "khana", "chai", "coffee",
             "food delivery", "dinner", "lunch", "biryani house", "sweets", "ice cream", "restorant"],
    "Groceries": ["grocery", "kirana", "supermarket", "vegetables", "sabzi", "sabzi mandi", "milk",
                  "fruits", "ration", "dairy", "general store", "kirana store"],
    "Entertainment": ["movie", "cinema", "ott", "gaming", "concert", "movie tickets", "streaming",
                      "film", "multiplex", "music subscription"],
    "Travel": ["cab", "taxi", "flight", "train ticket", "bus ticket", "petrol", "petrol pump", "fuel",
               "toll", "auto rickshaw", "airline", "hotel booking", "diesel", "parking"],
    "Shopping": ["clothes", "mall", "fashion", "store", "electronics", "shoes", "kapde", "shopping",
                 "online order", "mobile phone", "jewellery", "furniture"],
    "Bills": ["water bill", "gas bill", "mobile recharge", "recharge", "dth", "wifi", "house rent",
              "maintenance", "society maintenance", "bill payment", "loan emi", "insurance", "bijli bill",
              "electricity bill", "prepaid"],
    "Health": ["hospital", "pharmacy", "medical", "doctor", "clinic", "dawai", "medicine", "lab test",
               "dentist", "dr clinic", "consultation fee", "dr sharma clinic", "gym membership", "yoga", "diagnostics", "medical store"],
    "Education": ["school fees", "tuition", "course", "college fee", "books", "exam fee", "coaching",
                  "online course", "stationery"],
    "Others": ["ramesh kumar", "suresh", "priya sharma", "amit", "mom", "dad", "friend", "self transfer",
               "atm cash withdrawal", "cash withdrawal", "atm", "neha singh", "rahul", "sharma ji",
               "transfer to friend", "pocket money"],
}

# ---------- SMS templates in real Indian bank / UPI styles + Hinglish ----------
TEMPLATES = [
    "Rs.{amt} debited for {m}",
    "{m} Rs.{amt} deducted",
    "Your A/c XX{acct} is debited by Rs {amt}.00 on 12-Nov-26 trf to {m} Ref No {ref}",
    "UPI-{M}-{ref}@ybl Rs.{amt} debited from A/c XX{acct}",
    "Rs {amt} spent on HDFC Bank Card XX{acct} at {m} on 12-11-2026",
    "INR {amt} paid to {m} via UPI. Ref {ref}",
    "{m} pe {amt} kharch hue",
    "{m} ko Rs.{amt} bheje UPI se",
    "{m} ka bill {amt} bhara",
    "Sent Rs.{amt} to {m} from A/c XX{acct} UPI Ref {ref}",
    "Txn of Rs.{amt} at {m} on ICICI Card XX{acct}. Avl limit Rs 50000",
    "Payment of Rs.{amt} to {m} successful",
    "Rs.{amt} withdrawn/paid towards {m} A/c {acct}",
    "{m} ke liye {amt} rupaye diye",
]


def _typo(word, rng):
    """Randomly delete or swap a character to simulate typos like 'swigy'."""
    if len(word) < 5:
        return word
    i = rng.randint(1, len(word) - 2)
    if rng.random() < 0.5:
        return word[:i] + word[i + 1:]
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def make_training_data(per_class=90, seed=42):
    rng = random.Random(seed)
    texts, labels = [], []
    for cat in list(RULE_KEYWORDS) + ["Others"]:
        pool = RULE_KEYWORDS.get(cat, []) + CONTEXT_WORDS.get(cat, [])
        for _ in range(per_class):
            m = rng.choice(pool)
            if rng.random() < 0.15:
                m = " ".join(_typo(w, rng) for w in m.split())
            if rng.random() < 0.25:
                m = m.title()
            fill = dict(
                m=m, M=m.upper().replace(" ", ""),
                amt=rng.choice([49, 99, 149, 250, 450, 649, 1200]) if rng.random() < 0.5 else rng.randint(20, 5000),
                acct=rng.randint(1000, 9999), ref=rng.randint(10**8, 10**9 - 1),
            )
            texts.append(rng.choice(TEMPLATES).format(**fill))
            labels.append(cat)
    return texts, labels


# ---------- Hand-written test set (different phrasing from the templates) ----------
TEST_SET = [
    # Food
    ("Rs.450 debited for Swiggy", "Food"),
    ("UPI-ZOMATO-zomato@hdfcbank Rs.289 debited from A/c XX4521", "Food"),
    ("Spent Rs.1250 on HDFC Bank Card XX9087 at Dominos Pizza on 12-11-26", "Food"),
    ("Swiggy pe 450 kharch hue", "Food"),
    ("Paid Rs.320 to Barista Coffee via UPI", "Food"),
    ("Rs.180 paid at Burger Singh", "Food"),
    ("restorant bill 850 bhara", "Food"),
    # Groceries
    ("Blinkit Rs.540 deducted", "Groceries"),
    ("Rs.2300 spent at D-Mart Powai", "Groceries"),
    ("Sabzi mandi pe 300 kharch hue", "Groceries"),
    ("Rs.95 paid to Local Kirana Store", "Groceries"),
    # Entertainment
    ("Netflix Rs.649 deducted", "Entertainment"),
    ("Rs.119 debited for Spotify India", "Entertainment"),
    ("UPI-BOOKMYSHOW-8827361@ybl Rs.760 debited", "Entertainment"),
    ("Rs.1499 debited for Hotstar annual plan", "Entertainment"),
    ("INOX movie tickets Rs.640 paid", "Entertainment"),
    # Travel
    ("Rs.220 paid to Uber India", "Travel"),
    ("Rs.1,840 debited towards IRCTC ticket", "Travel"),
    ("Ola cab ka 340 diya", "Travel"),
    ("Rs.2400 spent at petrol pump", "Travel"),
    ("FASTag recharge Rs.500 debited", "Travel"),
    # Shopping
    ("Amazon Rs.1299 debited", "Shopping"),
    ("Rs.2499 spent at Myntra", "Shopping"),
    ("Flipkart pe 899 kharch hue", "Shopping"),
    ("Rs.1500 paid at Zudio clothes store", "Shopping"),
    # Bills
    ("Rs.1200 bijli bill bhara", "Bills"),
    ("Airtel postpaid Rs.799 debited", "Bills"),
    ("House rent Rs.15000 paid", "Bills"),
    ("Rs.3200 debited for LIC premium", "Bills"),
    ("Rs.1850 electricity bill paid via UPI", "Bills"),
    ("ACT Fibernet Rs.1180 deducted", "Bills"),
    ("Rs.599 mobile recharge successful", "Bills"),
    # Health
    ("Rs.1500 debited for Cult Fit gym membership", "Health"),
    ("Apollo Pharmacy Rs.420 paid", "Health"),
    ("Rs.800 paid to Dr Mehta clinic", "Health"),
    ("dawai ke 250 diye", "Health"),
    # Education
    ("Rs.4999 debited for Udemy course", "Education"),
    ("School fees Rs.12000 paid", "Education"),
    # Others
    ("Sent Rs.500 to Ramesh Kumar from A/c XX1234", "Others"),
    ("Rs.2000 ATM cash withdrawal", "Others"),
    ("Rs.300 paid to Priya Sharma via UPI", "Others"),
    # Income (credits)
    ("Rs.50000 credited to A/c XX1234 salary", "Income"),
    ("Rs.250 refund received from Amazon", "Income"),
]


# ---------- Task 2: dummy transactions (28) ----------
from datetime import date

DEMO_TODAY = date(2026, 11, 26)

TRANSACTIONS = [
    # Netflix, Rs.649 monthly
    {"date": "2026-08-05", "sms": "Netflix Rs.649 deducted"},
    {"date": "2026-09-05", "sms": "Netflix Rs.649 deducted"},
    {"date": "2026-10-05", "sms": "Netflix Rs.649 deducted"},
    {"date": "2026-11-05", "sms": "Netflix Rs.649 deducted"},
    # Spotify, Rs.299 monthly
    {"date": "2026-08-12", "sms": "Rs.299 debited for Spotify India"},
    {"date": "2026-09-12", "sms": "Rs.299 debited for Spotify India"},
    {"date": "2026-10-12", "sms": "Rs.299 debited for Spotify India"},
    {"date": "2026-11-12", "sms": "Rs.299 debited for Spotify India"},
    # Gym, Rs.1500 monthly (paid a day late sometimes)
    {"date": "2026-08-03", "sms": "Rs.1500 debited for Cult Fit gym membership"},
    {"date": "2026-09-03", "sms": "Rs.1500 debited for Cult Fit gym membership"},
    {"date": "2026-10-04", "sms": "Rs.1500 debited for Cult Fit gym membership"},
    {"date": "2026-11-03", "sms": "Rs.1500 debited for Cult Fit gym membership"},
    # Rent, Rs.15000 on the 1st
    {"date": "2026-08-01", "sms": "Your A/c XX1234 is debited by Rs 15000.00 trf to Rent Ref No 884412"},
    {"date": "2026-09-01", "sms": "Your A/c XX1234 is debited by Rs 15000.00 trf to Rent Ref No 884413"},
    {"date": "2026-10-01", "sms": "Your A/c XX1234 is debited by Rs 15000.00 trf to Rent Ref No 884414"},
    {"date": "2026-11-01", "sms": "Your A/c XX1234 is debited by Rs 15000.00 trf to Rent Ref No 884415"},
    # Swiggy: frequent but irregular amount and gaps (NOT a subscription)
    {"date": "2026-08-09", "sms": "Rs.320 debited for Swiggy"},
    {"date": "2026-08-22", "sms": "UPI-SWIGGY-9876@ybl Rs.450 debited from A/c XX1234"},
    {"date": "2026-09-14", "sms": "Rs.280 debited for Swiggy"},
    {"date": "2026-10-02", "sms": "Swiggy pe 510 kharch hue"},
    {"date": "2026-10-19", "sms": "Rs.390 debited for Swiggy"},
    {"date": "2026-11-08", "sms": "Rs.620 debited for Swiggy"},
    {"date": "2026-11-20", "sms": "Rs.260 debited for Swiggy"},
    # One-offs
    {"date": "2026-09-20", "sms": "Rs.220 paid to Uber India"},
    {"date": "2026-10-25", "sms": "Rs.340 paid to Uber India"},
    {"date": "2026-09-28", "sms": "Amazon Rs.1299 debited"},
    {"date": "2026-11-15", "sms": "Amazon Rs.899 debited"},
    {"date": "2026-10-10", "sms": "UPI-ZOMATO-zomato@hdfcbank Rs.289 debited from A/c XX1234"},
]


# ---------- Task 3: extra dummy data for insights ----------
EXTRA_TRANSACTIONS = [
    # Hotstar Rs.299 monthly (barely watched)
    {"date": "2026-08-20", "sms": "Rs.299 debited for Hotstar"},
    {"date": "2026-09-20", "sms": "Rs.299 debited for Hotstar"},
    {"date": "2026-10-20", "sms": "Rs.299 debited for Hotstar"},
    {"date": "2026-11-20", "sms": "Rs.299 debited for Hotstar"},
    # YouTube Premium Rs.129 monthly (unused)
    {"date": "2026-08-15", "sms": "YouTube Premium Rs.129 deducted"},
    {"date": "2026-09-15", "sms": "YouTube Premium Rs.129 deducted"},
    {"date": "2026-10-15", "sms": "YouTube Premium Rs.129 deducted"},
    {"date": "2026-11-15", "sms": "YouTube Premium Rs.129 deducted"},
    # Food spike in November (Zomato + Dominos)
    {"date": "2026-11-14", "sms": "UPI-ZOMATO-zomato@hdfcbank Rs.480 debited from A/c XX1234"},
    {"date": "2026-11-23", "sms": "Spent Rs.305 on HDFC Bank Card XX9087 at Dominos on 23-11-26"},
    # Groceries
    {"date": "2026-10-06", "sms": "Blinkit Rs.540 deducted"},
    {"date": "2026-10-21", "sms": "Blinkit Rs.620 deducted"},
    {"date": "2026-11-04", "sms": "Blinkit Rs.480 deducted"},
    {"date": "2026-11-18", "sms": "Blinkit Rs.590 deducted"},
]
EXPENSES = TRANSACTIONS + EXTRA_TRANSACTIONS

# Dummy "days since last used" per subscription (in the real app: from usage / app-open / check-in data)
USAGE_DAYS = {"netflix": 3, "spotify": 1, "cult fit": 41, "hotstar": 74, "youtube premium": 60}


# ---------- Hard test set: merchants / phrasing NOT in the rules or training data ----------
HARD_TEST_SET = [
    ("Rs.340 paid to Wow Momo via UPI", "Food"),
    ("Third Wave Coffee Rs.280 debited", "Food"),
    ("Rs.620 spent at Theobroma bakery on ICICI Card XX4410", "Food"),
    ("Rs.410 debited for Licious", "Groceries"),
    ("Country Delight milk Rs.1450 deducted", "Groceries"),
    ("UPI-SPENCERS-5532@okaxis Rs.870 debited", "Groceries"),
    ("Rs.199 debited for Aha video subscription", "Entertainment"),
    ("Audible Rs.199 deducted", "Entertainment"),
    ("Paytm Insider concert tickets Rs.2500 paid", "Entertainment"),
    ("Rs.145 paid to Namma Yatri auto", "Travel"),
    ("Rs.3200 debited for AirAsia flight booking", "Travel"),
    ("Abhibus Rs.780 deducted bus ticket", "Travel"),
    ("Rs.699 spent at Bewakoof", "Shopping"),
    ("Rs.1799 paid at Lifestyle store on Card XX1209", "Shopping"),
    ("Rs.2200 debited for Mahavitaran electricity", "Bills"),
    ("Tata Play recharge Rs.450 done", "Bills"),
    ("Rs.5600 paid to Bharti AXA insurance premium", "Bills"),
    ("Healthians lab test Rs.1200 debited", "Health"),
    ("Rs.950 paid at Max Hospital", "Health"),
    ("Rs.2999 debited for Physics Wallah course", "Education"),
    ("Rs.1500 sent to Anita Verma via UPI", "Others"),
    ("Rs.700 paid to Mohan Lal", "Others"),
    ("Rs.10000 credited to A/c XX1234 from Amit", "Income"),
]
