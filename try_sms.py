from categorizer import ExpenseCategorizer

c = ExpenseCategorizer().fit()
while True:
    sms = input("\nPaste SMS (or type q to quit): ")
    if sms.strip().lower() == "q":
        break
    print(c.categorize(sms))