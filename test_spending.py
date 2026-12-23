import pandas as pd
from datetime import date, timedelta

from database import (
    get_connection,
    get_receipts,
    save_receipt
)


# ==================== SELECT TEST ACCOUNT ====================

connection = get_connection()

try:
    users = pd.read_sql_query(
        "SELECT id, full_name, email FROM users",
        connection
    )
finally:
    connection.close()

print("\n===== AVAILABLE ACCOUNTS =====")
print(users.to_string(index=False))

user_id = int(input("\nEnter Muadh's User ID: "))

selected_user = users[users["id"] == user_id]

if selected_user.empty:
    raise SystemExit("User not found.")

print("\nSelected account:")
print(selected_user.to_string(index=False))

confirmation = input(
    "\nIs this Muadh's TEST account? (yes/no): "
)

if confirmation.lower().strip() != "yes":
    raise SystemExit("Test cancelled.")


# ==================== TEST DATA ====================

today = date.today()

test_receipts = [
    {
        "image_name": "TEST_SPENDING_PREVIOUS",
        "receipt_date": today - timedelta(days=27),
        "amount": 1000.0
    },
    {
        "image_name": "TEST_SPENDING_RECENT",
        "receipt_date": today - timedelta(days=3),
        "amount": 1600.0
    }
]

existing_receipts = get_receipts(user_id)

for receipt in test_receipts:

    if receipt["image_name"] in existing_receipts[
        "Image_Name"
    ].values:

        print("Test receipt already exists.")
        continue

    save_receipt(
        user_id=user_id,
        image_name=receipt["image_name"],
        receipt_date=receipt["receipt_date"],
        receipt_total=receipt["amount"],
        products=[
            {
                "Description": "Test clothing purchase",
                "Amount_MKD": receipt["amount"],
                "Category": "Clothing & Accessories",
                "Naive_Bayes_Category": None,
                "Logistic_Regression_Category": None,
                "Naive_Bayes_Confidence": None,
                "Logistic_Regression_Confidence": None
            }
        ],
        confirmed=True
    )

    print(
        f"Test receipt saved: "
        f"{receipt['receipt_date']} | "
        f"{receipt['amount']} MKD"
    )


print("\n===== TEST DATA READY =====")
print("Previous spending: 1000 MKD")
print("Recent spending: 1600 MKD")
print("Expected increase: 60%")
print("Expected difference: 600 MKD")