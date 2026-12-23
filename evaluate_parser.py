import json
import pandas as pd
import unicodedata
import re

from pathlib import Path
from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment
from decimal import Decimal


# ==================== CONFIGURATION ====================

GROUND_TRUTH_PATH = Path("dataset/ocr_ground_truth.csv")
PARSER_PATH = Path("results/receipt_parser_v2.json")

RESULTS_FOLDER = Path("results")

SIMILARITY_THRESHOLD = 0.80


# ==================== NORMALIZATION ====================

def normalize(text):

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()

    mapping = str.maketrans({
        "а": "a", "в": "b", "е": "e",
        "к": "k", "м": "m", "н": "h",
        "о": "o", "р": "p", "с": "c",
        "т": "t", "х": "x", "у": "y",
        "ј": "j"
    })

    text = text.translate(mapping)
    text = re.sub(r"[^\w\s]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def similarity(first, second):

    return SequenceMatcher(
        None,
        normalize(first),
        normalize(second),
        autojunk=False
    ).ratio()


# ==================== VALUE COMPARISON ====================

def price_correct(expected, detected):

    if pd.isna(expected) or pd.isna(detected):
        return False

    return (
        Decimal(str(expected)).quantize(Decimal("0.01"))
        ==
        Decimal(str(detected)).quantize(Decimal("0.01"))
    )


def normalize_date(value):

    if pd.isna(value):
        return None

    parsed = pd.to_datetime(
        value,
        dayfirst=True,
        errors="coerce"
    ) if not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", str(value)
    ) else pd.to_datetime(
        value,
        format="%Y-%m-%d",
        errors="coerce"
    )

    if pd.isna(parsed):
        return None

    return parsed.strftime("%Y-%m-%d")


def percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return round(
        numerator / denominator * 100,
        2
    )


# ==================== PRODUCT MATCHING ====================

def match_products(expected_products, detected_products):

    if not expected_products or not detected_products:
        return []

    scores = []

    for expected in expected_products:

        row = []

        for detected in detected_products:

            score = similarity(
                expected["Description"],
                detected["Description"]
            )

            row.append(score)

        scores.append(row)

    # One-to-one matching.
    # Prioritize valid matches, then text similarity.

    costs = [
        [
            -(1000 + score)
            if score >= SIMILARITY_THRESHOLD
            else 0
            for score in row
        ]
        for row in scores
    ]

    expected_indices, detected_indices = (
        linear_sum_assignment(costs)
    )

    matches = []

    for expected_index, detected_index in zip(
        expected_indices,
        detected_indices
    ):

        score = scores[expected_index][detected_index]

        if score >= SIMILARITY_THRESHOLD:

            matches.append({
                "Expected_Index": expected_index,
                "Detected_Index": detected_index,
                "Similarity": score
            })

    return matches


# ==================== LOAD DATA ====================

ground_truth = pd.read_csv(GROUND_TRUTH_PATH)

with open(PARSER_PATH, "r", encoding="utf-8") as file:

    parser_results = json.load(file)


RESULTS_FOLDER.mkdir(exist_ok=True)


# ==================== COUNTERS ====================

total_expected_products = 0
total_detected_products = 0

correct_products = 0
correct_prices = 0
correct_dates = 0
correct_totals = 0

total_receipts = 0

similarity_sum = 0

product_details = []
receipt_details = []


# ==================== EVALUATION ====================

for image_name, group in ground_truth.groupby(
    "Image_Name",
    sort=False
):

    total_receipts += 1

    receipt_id = group.iloc[0]["Receipt_ID"]

    expected_products = group.to_dict("records")

    parsed_receipt = parser_results.get(
        image_name,
        {}
    )

    detected_products = parsed_receipt.get(
        "Products",
        []
    )

    total_expected_products += len(expected_products)
    total_detected_products += len(detected_products)

    matches = match_products(
        expected_products,
        detected_products
    )

    matched_expected = set()
    matched_detected = set()

    receipt_correct_prices = 0

    # ==================== MATCHED PRODUCTS ====================

    for match in matches:

        expected_index = match["Expected_Index"]
        detected_index = match["Detected_Index"]

        expected = expected_products[expected_index]
        detected = detected_products[detected_index]

        score = match["Similarity"]

        matched_expected.add(expected_index)
        matched_detected.add(detected_index)

        correct_products += 1
        similarity_sum += score

        is_price_correct = price_correct(
            expected["Amount_MKD"],
            detected["Amount_MKD"]
        )

        if is_price_correct:

            correct_prices += 1
            receipt_correct_prices += 1

        product_details.append({
            "Receipt_ID": receipt_id,
            "Image_Name": image_name,
            "Expected_Product": expected["Description"],
            "Detected_Product": detected["Description"],
            "Similarity_Percent": round(score * 100, 2),
            "Expected_Price": expected["Amount_MKD"],
            "Detected_Price": detected["Amount_MKD"],
            "Product_Correct": True,
            "Price_Correct": is_price_correct,
            "Status": "Matched"
        })

    # ==================== MISSING PRODUCTS ====================

    for index, expected in enumerate(expected_products):

        if index not in matched_expected:

            product_details.append({
                "Receipt_ID": receipt_id,
                "Image_Name": image_name,
                "Expected_Product": expected["Description"],
                "Detected_Product": None,
                "Similarity_Percent": 0,
                "Expected_Price": expected["Amount_MKD"],
                "Detected_Price": None,
                "Product_Correct": False,
                "Price_Correct": False,
                "Status": "Missing"
            })

    # ==================== UNMATCHED DETECTIONS ====================

    for index, detected in enumerate(detected_products):

        if index not in matched_detected:

            product_details.append({
                "Receipt_ID": receipt_id,
                "Image_Name": image_name,
                "Expected_Product": None,
                "Detected_Product": detected["Description"],
                "Similarity_Percent": 0,
                "Expected_Price": None,
                "Detected_Price": detected["Amount_MKD"],
                "Product_Correct": False,
                "Price_Correct": False,
                "Status": "Unmatched detection"
            })

    # ==================== DATE EVALUATION ====================

    expected_date = normalize_date(
        group.iloc[0]["Date"]
    )

    detected_date = normalize_date(
        parsed_receipt.get("Date")
    )

    is_date_correct = (
        expected_date is not None
        and expected_date == detected_date
    )

    if is_date_correct:
        correct_dates += 1

    # ==================== TOTAL EVALUATION ====================

    expected_total = group.iloc[0]["Receipt_Total_MKD"]

    detected_total = parsed_receipt.get(
        "Receipt_Total_MKD"
    )

    is_total_correct = price_correct(
        expected_total,
        detected_total
    )

    if is_total_correct:
        correct_totals += 1

    receipt_details.append({
        "Receipt_ID": receipt_id,
        "Image_Name": image_name,
        "Expected_Products": len(expected_products),
        "Detected_Products": len(detected_products),
        "Correct_Products": len(matches),
        "Correct_Prices": receipt_correct_prices,
        "Expected_Date": expected_date,
        "Detected_Date": detected_date,
        "Date_Correct": is_date_correct,
        "Expected_Total": expected_total,
        "Detected_Total": detected_total,
        "Total_Correct": is_total_correct
    })


# ==================== FINAL METRICS ====================

precision = percentage(
    correct_products,
    total_detected_products
)

recall = percentage(
    correct_products,
    total_expected_products
)

f1_score = (
    round(
        2 * precision * recall / (precision + recall),
        2
    )
    if precision + recall > 0
    else 0
)

average_similarity = percentage(
    similarity_sum,
    correct_products
)

price_accuracy = percentage(
    correct_prices,
    total_expected_products
)

matched_price_accuracy = percentage(
    correct_prices,
    correct_products
)

date_accuracy = percentage(
    correct_dates,
    total_receipts
)

total_accuracy = percentage(
    correct_totals,
    total_receipts
)


# ==================== SAVE RESULTS ====================

metrics = pd.DataFrame([{

    "Parser": "Hybrid Parser V2",

    "Total_Receipts": total_receipts,

    "Expected_Products": total_expected_products,

    "Detected_Products": total_detected_products,

    "Correct_Products": correct_products,

    "Product_Precision_Percent": precision,

    "Product_Recall_Percent": recall,

    "Product_F1_Percent": f1_score,

    "Average_Matched_Similarity_Percent": average_similarity,

    "Correct_Prices": correct_prices,

    "Price_Accuracy_Percent": price_accuracy,

    "Matched_Price_Accuracy_Percent": matched_price_accuracy,

    "Correct_Dates": correct_dates,

    "Date_Accuracy_Percent": date_accuracy,

    "Correct_Totals": correct_totals,

    "Total_Accuracy_Percent": total_accuracy

}])


metrics.to_csv(
    RESULTS_FOLDER / "parser_v2_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(product_details).to_csv(
    RESULTS_FOLDER / "parser_v2_product_details.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(receipt_details).to_csv(
    RESULTS_FOLDER / "parser_v2_receipt_details.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================== PRINT RESULTS ====================

print("\n===== HYBRID PARSER V2 EVALUATION =====")

print("\nDataset statistics:")

print("Total receipts:", total_receipts)
print("Expected products:", total_expected_products)
print("Detected products:", total_detected_products)
print("Correct products:", correct_products)

print("\nProduct extraction metrics:")

print(f"Precision: {precision:.2f}%")
print(f"Recall: {recall:.2f}%")
print(f"F1-score: {f1_score:.2f}%")
print(f"Average matched similarity: {average_similarity:.2f}%")

print("\nPrice evaluation:")

print(
    f"Correct prices: "
    f"{correct_prices}/{total_expected_products}"
)

print(f"Price accuracy: {price_accuracy:.2f}%")

print(
    f"Price accuracy among matched products: "
    f"{matched_price_accuracy:.2f}%"
)

print("\nDate evaluation:")

print(
    f"Correct dates: "
    f"{correct_dates}/{total_receipts}"
)

print(f"Date accuracy: {date_accuracy:.2f}%")

print("\nReceipt total evaluation:")

print(
    f"Correct totals: "
    f"{correct_totals}/{total_receipts}"
)

print(f"Total accuracy: {total_accuracy:.2f}%")

print("\nResults saved successfully.")

print("\n===== EVALUATION COMPLETED =====")