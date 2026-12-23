import json
import re
import unicodedata
import pandas as pd

from pathlib import Path
from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)


# ==================== CONFIGURATION ====================

GROUND_TRUTH_PATH = Path("dataset/ocr_ground_truth.csv")

CLASSIFIED_PATH = Path("results/classified_receipts.json")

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


# ==================== PRODUCT MATCHING ====================

def match_products(expected_products, detected_products):

    if not expected_products or not detected_products:
        return []

    scores = [
        [
            similarity(
                expected["Description"],
                detected["Description"]
            )
            for detected in detected_products
        ]
        for expected in expected_products
    ]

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

            matches.append((
                expected_index,
                detected_index,
                score
            ))

    return matches


# ==================== LOAD DATA ====================

ground_truth = pd.read_csv(GROUND_TRUTH_PATH)

with open(
    CLASSIFIED_PATH,
    "r",
    encoding="utf-8"
) as file:

    classified_receipts = json.load(file)


RESULTS_FOLDER.mkdir(exist_ok=True)


# ==================== COUNTERS ====================

total_expected = len(ground_truth)

total_detected = 0
total_matched = 0

details = []


# ==================== EVALUATION ====================

for image_name, group in ground_truth.groupby(
    "Image_Name",
    sort=False
):

    expected_products = group.to_dict("records")

    detected_products = classified_receipts.get(
        image_name,
        {}
    ).get("Products", [])

    total_detected += len(detected_products)

    matches = match_products(
        expected_products,
        detected_products
    )

    total_matched += len(matches)

    matched_expected = set()
    matched_detected = set()

    for expected_index, detected_index, score in matches:

        expected = expected_products[expected_index]

        detected = detected_products[detected_index]

        matched_expected.add(expected_index)
        matched_detected.add(detected_index)

        expected_category = expected["Category"]

        nb_prediction = detected.get(
            "Naive_Bayes_Category"
        )

        lr_prediction = detected.get(
            "Logistic_Regression_Category"
        )

        details.append({

            "Receipt_ID": expected["Receipt_ID"],

            "Image_Name": image_name,

            "Expected_Product": expected["Description"],

            "Detected_Product": detected["Description"],

            "Similarity_Percent": round(score * 100, 2),

            "Expected_Amount": expected["Amount_MKD"],

            "Detected_Amount": detected["Amount_MKD"],

            "Expected_Category": expected_category,

            "NB_Prediction": nb_prediction,

            "LR_Prediction": lr_prediction,

            "NB_Confidence": detected.get(
                "Naive_Bayes_Confidence"
            ),

            "LR_Confidence": detected.get(
                "Logistic_Regression_Confidence"
            ),

            "NB_Correct": (
                nb_prediction == expected_category
            ),

            "LR_Correct": (
                lr_prediction == expected_category
            ),

            "Models_Agree": detected.get("Models_Agree"),

            "Status": "Matched"

        })

    # Products missing from OCR output

    for index, expected in enumerate(expected_products):

        if index not in matched_expected:

            details.append({

                "Receipt_ID": expected["Receipt_ID"],

                "Image_Name": image_name,

                "Expected_Product": expected["Description"],

                "Detected_Product": None,

                "Similarity_Percent": 0,

                "Expected_Amount": expected["Amount_MKD"],

                "Detected_Amount": None,

                "Expected_Category": expected["Category"],

                "NB_Prediction": None,

                "LR_Prediction": None,

                "NB_Confidence": None,

                "LR_Confidence": None,

                "NB_Correct": False,

                "LR_Correct": False,

                "Models_Agree": None,

                "Status": "Missing product"

            })

    # Detected products without a valid match

    for index, detected in enumerate(detected_products):

        if index not in matched_detected:

            details.append({

                "Receipt_ID": group.iloc[0]["Receipt_ID"],

                "Image_Name": image_name,

                "Expected_Product": None,

                "Detected_Product": detected["Description"],

                "Similarity_Percent": 0,

                "Expected_Amount": None,

                "Detected_Amount": detected["Amount_MKD"],

                "Expected_Category": None,

                "NB_Prediction": detected.get(
                    "Naive_Bayes_Category"
                ),

                "LR_Prediction": detected.get(
                    "Logistic_Regression_Category"
                ),

                "NB_Confidence": detected.get(
                    "Naive_Bayes_Confidence"
                ),

                "LR_Confidence": detected.get(
                    "Logistic_Regression_Confidence"
                ),

                "NB_Correct": False,

                "LR_Correct": False,

                "Models_Agree": detected.get(
                    "Models_Agree"
                ),

                "Status": "Unmatched detection"

            })


# ==================== RESULTS DATAFRAME ====================

details_df = pd.DataFrame(details)

matched_df = details_df[
    details_df["Status"] == "Matched"
].copy()

metrics = []


# ==================== MODEL EVALUATION ====================

models = [
    ("Naive Bayes", "NB_Prediction", "NB_Correct"),
    ("Logistic Regression", "LR_Prediction", "LR_Correct")
]

for model_name, prediction_column, correct_column in models:

    classified_df = matched_df[
        matched_df[prediction_column].notna()
    ].copy()

    classified_count = len(classified_df)

    correct_count = int(
        classified_df[correct_column].sum()
    )

    if classified_count > 0:

        y_true = classified_df["Expected_Category"]

        y_pred = classified_df[prediction_column]

        accuracy = accuracy_score(
            y_true,
            y_pred
        ) * 100

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            y_pred
        ) * 100

        macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=sorted(y_true.unique()),
            zero_division=0
        ) * 100

    else:

        accuracy = 0
        balanced_accuracy = 0
        macro_f1 = 0

    # All detected rows with a category prediction

    predicted_count = int(
        details_df[prediction_column].notna().sum()
    )

    # End-to-end recall includes missing products

    end_to_end_recall = (
        correct_count / total_expected * 100
        if total_expected > 0
        else 0
    )

    # End-to-end precision includes unmatched predictions

    end_to_end_precision = (
        correct_count / predicted_count * 100
        if predicted_count > 0
        else 0
    )

    end_to_end_f1 = (
        2 * end_to_end_precision * end_to_end_recall
        / (end_to_end_precision + end_to_end_recall)
        if end_to_end_precision + end_to_end_recall > 0
        else 0
    )

    metrics.append({

        "Model": model_name,

        "Expected_Products": total_expected,

        "Detected_Products": total_detected,

        "Matched_Products": total_matched,

        "Matched_Classified_Products": classified_count,

        "Total_Predictions": predicted_count,

        "Correct_Classifications": correct_count,

        "Classification_Accuracy_Percent": round(
            accuracy, 2
        ),

        "Balanced_Accuracy_Percent": round(
            balanced_accuracy, 2
        ),

        "Macro_F1_Percent": round(
            macro_f1, 2
        ),

        "End_to_End_Precision_Percent": round(
            end_to_end_precision, 2
        ),

        "End_to_End_Recall_Percent": round(
            end_to_end_recall, 2
        ),

        "End_to_End_F1_Percent": round(
            end_to_end_f1, 2
        )

    })


# ==================== SAVE RESULTS ====================

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    RESULTS_FOLDER / "pipeline_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

details_df.to_csv(
    RESULTS_FOLDER / "pipeline_product_details.csv",
    index=False,
    encoding="utf-8-sig"
)

details_df[
    (details_df["NB_Correct"] == False)
    |
    (details_df["LR_Correct"] == False)
].to_csv(
    RESULTS_FOLDER / "pipeline_errors.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================== PRINT RESULTS ====================

print("\n===== OCR + AI PIPELINE EVALUATION =====")

print("\nDataset statistics:")

print(
    "Total receipts:",
    ground_truth["Image_Name"].nunique()
)

print("Expected products:", total_expected)

print("Detected products:", total_detected)

print("Matched products:", total_matched)

for result in metrics:

    print("\n" + "=" * 60)

    print(result["Model"])

    print("=" * 60)

    print(
        "Matched classified products:",
        result["Matched_Classified_Products"]
    )

    print(
        "Correct classifications:",
        result["Correct_Classifications"]
    )

    print(
        "Classification accuracy:",
        f"{result['Classification_Accuracy_Percent']:.2f}%"
    )

    print(
        "Balanced accuracy:",
        f"{result['Balanced_Accuracy_Percent']:.2f}%"
    )

    print(
        "Macro F1-score:",
        f"{result['Macro_F1_Percent']:.2f}%"
    )

    print(
        "End-to-end precision:",
        f"{result['End_to_End_Precision_Percent']:.2f}%"
    )

    print(
        "End-to-end recall:",
        f"{result['End_to_End_Recall_Percent']:.2f}%"
    )

    print(
        "End-to-end F1-score:",
        f"{result['End_to_End_F1_Percent']:.2f}%"
    )

print("\nResults saved successfully.")

print("\n===== PIPELINE EVALUATION COMPLETED =====")