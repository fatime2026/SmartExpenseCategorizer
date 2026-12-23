import json
import joblib
import pandas as pd

from pathlib import Path


# ==================== CONFIGURATION ====================

PARSER_PATH = Path("results/receipt_parser_v2.json")

NB_MODEL_PATH = Path("models/final_naive_bayes.pkl")

LR_MODEL_PATH = Path("models/final_logistic_regression.pkl")

RESULTS_FOLDER = Path("results")


# ==================== LOAD MODELS ====================

nb_model = joblib.load(NB_MODEL_PATH)

lr_model = joblib.load(LR_MODEL_PATH)


# ==================== PRODUCT CLASSIFICATION ====================

def classify_product(description, amount):

    if not description or amount is None:

        return {
            "Naive_Bayes_Category": None,
            "Naive_Bayes_Confidence": None,
            "Logistic_Regression_Category": None,
            "Logistic_Regression_Confidence": None,
            "Models_Agree": None,
            "Suggested_Category": None,
            "Needs_Review": True,
            "Review_Reason": "Missing description or amount"
        }

    input_data = pd.DataFrame([{
        "Description": description,
        "Amount_MKD": float(amount)
    }])

    # Naive Bayes prediction

    nb_prediction = nb_model.predict(input_data)[0]

    nb_probabilities = nb_model.predict_proba(input_data)[0]

    nb_confidence = float(max(nb_probabilities))

    # Logistic Regression prediction

    lr_prediction = lr_model.predict(input_data)[0]

    lr_probabilities = lr_model.predict_proba(input_data)[0]

    lr_confidence = float(max(lr_probabilities))

    # Compare model predictions

    models_agree = bool(nb_prediction == lr_prediction)

    # Logistic Regression as the default model

    suggested_category = str(lr_prediction)

    if models_agree:

        review_reason = "Both models agree; verify OCR values"

    else:

        review_reason = "Models predict different categories"

    return {
        "Naive_Bayes_Category": str(nb_prediction),

        "Naive_Bayes_Confidence": round(
            nb_confidence * 100, 2
        ),

        "Logistic_Regression_Category": str(lr_prediction),

        "Logistic_Regression_Confidence": round(
            lr_confidence * 100, 2
        ),

        "Models_Agree": models_agree,

        "Suggested_Category": suggested_category,

        "Needs_Review": True,

        "Review_Reason": review_reason
    }


# ==================== RECEIPT CLASSIFICATION ====================

def classify_receipt(receipt):

    classified_products = []

    for product in receipt.get("Products", []):

        classification = classify_product(
            product.get("Description"),
            product.get("Amount_MKD")
        )

        classified_product = {
            **product,
            **classification
        }

        classified_products.append(classified_product)

    return {
        **receipt,
        "Products": classified_products,
        "Needs_Review": True
    }


# ==================== TESTING ====================

if __name__ == "__main__":

    RESULTS_FOLDER.mkdir(exist_ok=True)

    with open(PARSER_PATH, "r", encoding="utf-8") as file:

        receipts = json.load(file)

    classified_receipts = {}

    csv_rows = []

    total_products = 0
    classified_count = 0
    agreement_count = 0
    disagreement_count = 0
    skipped_count = 0

    print("===== OCR + AI RECEIPT CLASSIFICATION =====")

    for image_name, receipt in receipts.items():

        classified_receipt = classify_receipt(receipt)

        classified_receipts[image_name] = classified_receipt

        print("\n" + "=" * 60)
        print("RECEIPT:", image_name)
        print("=" * 60)

        print("Date:", classified_receipt.get("Date"))

        for index, product in enumerate(
            classified_receipt["Products"],
            start=1
        ):

            total_products += 1

            print(f"\nProduct {index}")

            print("Description:", product["Description"])

            print("Amount:", product["Amount_MKD"], "MKD")

            if product["Suggested_Category"] is None:

                skipped_count += 1

                print("Classification skipped.")
                print("Reason:", product["Review_Reason"])

            else:

                classified_count += 1

                print(
                    "Naive Bayes:",
                    product["Naive_Bayes_Category"],
                    f"({product['Naive_Bayes_Confidence']}%)"
                )

                print(
                    "Logistic Regression:",
                    product["Logistic_Regression_Category"],
                    f"({product['Logistic_Regression_Confidence']}%)"
                )

                if product["Models_Agree"]:

                    agreement_count += 1

                    print("Models agree: Yes")

                else:

                    disagreement_count += 1

                    print("Models agree: No")

                print(
                    "Suggested category:",
                    product["Suggested_Category"]
                )

            print("Review:", product["Review_Reason"])

            csv_rows.append({

                "Image_Name": image_name,

                "Date": classified_receipt.get("Date"),

                "Description": product["Description"],

                "Amount_MKD": product["Amount_MKD"],

                "Naive_Bayes_Category":
                    product["Naive_Bayes_Category"],

                "Naive_Bayes_Confidence":
                    product["Naive_Bayes_Confidence"],

                "Logistic_Regression_Category":
                    product["Logistic_Regression_Category"],

                "Logistic_Regression_Confidence":
                    product["Logistic_Regression_Confidence"],

                "Models_Agree": product["Models_Agree"],

                "Suggested_Category":
                    product["Suggested_Category"],

                "Needs_Review": product["Needs_Review"],

                "Review_Reason": product["Review_Reason"]

            })

    # ==================== SAVE JSON ====================

    json_path = (
        RESULTS_FOLDER / "classified_receipts.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            classified_receipts,
            file,
            ensure_ascii=False,
            indent=4
        )

    # ==================== SAVE CSV ====================

    csv_path = (
        RESULTS_FOLDER / "classified_products.csv"
    )

    pd.DataFrame(csv_rows).to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ==================== SUMMARY ====================

    agreement_rate = (
        agreement_count / classified_count * 100
        if classified_count > 0
        else 0
    )

    print("\n===== FINAL SUMMARY =====")

    print("Total receipts:", len(classified_receipts))

    print("Total extracted products:", total_products)

    print("Classified products:", classified_count)

    print("Skipped products:", skipped_count)

    print("Model agreements:", agreement_count)

    print("Model disagreements:", disagreement_count)

    print(f"Model agreement rate: {agreement_rate:.2f}%")

    print("\nJSON saved:", json_path)

    print("CSV saved:", csv_path)

    print("\n===== CLASSIFICATION COMPLETED =====")