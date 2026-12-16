import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from text_normalization import normalize_text

original = pd.read_csv("dataset/development_original.csv")
improved = pd.read_csv("dataset/development_improved.csv")

y = original["Category"]
groups = original["Family_ID"]

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(cv.split(original, y, groups))

def create_model(use_amount):
    features = [
        ("text", TfidfVectorizer(
            preprocessor=normalize_text,
            analyzer="char_wb",
            ngram_range=(3, 6)
        ), "Description")
    ]

    if use_amount:
        features.append(
            ("amount", Pipeline([
                ("log", FunctionTransformer(np.log1p)),
                ("scale", MinMaxScaler(clip=True))
            ]), ["Amount_MKD"])
        )

    return Pipeline([
        ("features", ColumnTransformer(features)),
        ("classifier", LogisticRegression(
            C=5,
            class_weight="balanced",
            max_iter=2000
        ))
    ])

experiments = [
    ("Only Description", original, False),
    ("Original Prices", original, True),
    ("Improved Prices", improved, True)
]

results = []

for name, data, use_amount in experiments:
    scores = cross_validate(
        create_model(use_amount),
        data,
        y,
        cv=folds,
        scoring=["accuracy", "balanced_accuracy", "f1_macro"]
    )

    results.append({
        "Experiment": name,
        "Accuracy (%)": scores["test_accuracy"].mean() * 100,
        "Balanced Accuracy (%)":
            scores["test_balanced_accuracy"].mean() * 100,
        "Macro F1 (%)": scores["test_f1_macro"].mean() * 100
    })

results = pd.DataFrame(results)

print("\n===== DATASET IMPROVEMENT RESULTS =====")
print(results.round(2).to_string(index=False))

results.to_csv(
    "results/dataset_improvement.csv",
    index=False
)





from sklearn.svm import LinearSVC

svm_model = create_model(use_amount=True)

svm_model.set_params(
    classifier=LinearSVC(
        C=1,
        class_weight="balanced",
        max_iter=5000
    )
)

scores = cross_validate(
    svm_model,
    improved,
    y,
    cv=folds,
    scoring=["accuracy", "balanced_accuracy", "f1_macro"]
)

print("\n===== LINEAR SVC =====")

print("Accuracy:", 
      round(scores["test_accuracy"].mean() * 100, 2), "%")

print("Balanced Accuracy:",
      round(scores["test_balanced_accuracy"].mean() * 100, 2), "%")

print("Macro F1:",
      round(scores["test_f1_macro"].mean() * 100, 2), "%")




from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import f1_score

testing = pd.read_csv("dataset/testing_original.csv")

assert not set(improved["Family_ID"]).intersection(
    testing["Family_ID"]
)

svm_model.fit(improved, y)

predictions = svm_model.predict(testing)

print("\n===== FINAL TESTING =====")

print("Accuracy:",
      round(accuracy_score(testing["Category"], predictions) * 100, 2))

print("Balanced Accuracy:",
      round(balanced_accuracy_score(testing["Category"], predictions) * 100, 2))

print("Macro F1:",
      round(f1_score(testing["Category"], predictions, average="macro") * 100, 2))

print(classification_report(
    testing["Category"],
    predictions,
    zero_division=0
))




import joblib

joblib.dump(svm_model, "models/final_svm.pkl")

pd.DataFrame(classification_report(
    testing["Category"],
    predictions,
    output_dict=True,
    zero_division=0
)).transpose().to_csv("results/final_classification_report.csv")

print("Final model and report saved successfully!")