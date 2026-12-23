import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

Path("results").mkdir(exist_ok=True)

data = pd.read_csv("dataset/real_expenses.csv")

nb = joblib.load("models/final_naive_bayes.pkl")
lr = joblib.load("models/final_logistic_regression.pkl")

X = data[["Description", "Amount_MKD"]]
y = data["Category"]

models = {
    "Naive Bayes": nb,
    "Logistic Regression": lr
}

results = []

print("===== REAL RECEIPT EVALUATION =====")
print("Total samples:", len(data))
print("Total receipts:", data["Receipt_ID"].nunique())

print("\n===== CATEGORY DISTRIBUTION =====")
print(y.value_counts())

for name, model in models.items():

    predictions = model.predict(X)

    column = "NB_Prediction" if name == "Naive Bayes" else "LR_Prediction"

    data[column] = predictions

    results.append({
        "Model": name,
        "Accuracy (%)": accuracy_score(y, predictions) * 100,
        "Balanced Accuracy (%)": balanced_accuracy_score(y, predictions) * 100,
        "Macro F1 (%)": f1_score(
            y,
            predictions,
            average="macro",
            labels=sorted(y.unique()),
            zero_division=0
        ) * 100,
        "Correct Predictions": int((y == predictions).sum()),
        "Incorrect Predictions": int((y != predictions).sum())
    })

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(classification_report(
        y,
        predictions,
        zero_division=0
    ))

    errors = data[y != predictions]

    filename = name.lower().replace(" ", "_")

    errors.to_csv(
        f"results/real_{filename}_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

results_df = pd.DataFrame(results)

print("\n===== FINAL REAL TEST RESULTS =====")
print(results_df.round(2).to_string(index=False))

majority_baseline = y.value_counts(normalize=True).max() * 100

print(f"\nMajority Class Baseline: {majority_baseline:.2f}%")

results_df.to_csv(
    "results/real_test_metrics.csv",
    index=False
)

data.to_csv(
    "results/real_test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAll results saved successfully!")