import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

from text_normalization import normalize_text


# 1. Load datasets
development = pd.read_csv("dataset/development_improved.csv")
testing = pd.read_csv("dataset/testing_original.csv")

y = development["Category"]
groups = development["Family_ID"]
y_test = testing["Category"]

print("Development samples:", len(development))
print("Testing samples:", len(testing))

overlap = set(groups).intersection(testing["Family_ID"])

print("Family overlap:", len(overlap))

assert len(overlap) == 0


# 2. Cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(cv.split(development, y, groups))


# 3. Prepare features and model
def create_model(classifier):

    features = ColumnTransformer([
        ("text", TfidfVectorizer(
            preprocessor=normalize_text,
            analyzer="char_wb",
            ngram_range=(3, 6)
        ), "Description"),

        ("amount", Pipeline([
            ("log", FunctionTransformer(np.log1p)),
            ("scale", MinMaxScaler(clip=True))
        ]), ["Amount_MKD"])
    ])

    return Pipeline([
        ("features", features),
        ("classifier", classifier)
    ])


# 4. Define the two algorithms
models = {
    "Naive Bayes": create_model(
        MultinomialNB()
    ),

    "Logistic Regression": create_model(
        LogisticRegression(
            C=5,
            class_weight="balanced",
            max_iter=2000
        )
    )
}

cv_results = []
test_results = []


# 5. Train and evaluate both algorithms
for name, model in models.items():

    print("\n" + "=" * 50)
    print(name)

    scores = cross_validate(
        model,
        development,
        y,
        cv=folds,
        scoring=[
            "accuracy",
            "balanced_accuracy",
            "f1_macro"
        ]
    )

    cv_results.append({
        "Model": name,
        "Accuracy (%)": scores["test_accuracy"].mean() * 100,
        "Balanced Accuracy (%)":
            scores["test_balanced_accuracy"].mean() * 100,
        "Macro F1 (%)": scores["test_f1_macro"].mean() * 100
    })

    # Final training
    model.fit(development, y)

    # Final testing
    predictions = model.predict(testing)

    test_results.append({
        "Model": name,
        "Accuracy (%)":
            accuracy_score(y_test, predictions) * 100,
        "Balanced Accuracy (%)":
            balanced_accuracy_score(y_test, predictions) * 100,
        "Macro F1 (%)":
            f1_score(y_test, predictions, average="macro") * 100
    })

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save trained model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/final_{filename}.pkl"
    )


# 6. Display results
cv_results = pd.DataFrame(cv_results)
test_results = pd.DataFrame(test_results)

print("\n===== CROSS-VALIDATION RESULTS =====")
print(cv_results.round(2).to_string(index=False))

print("\n===== FINAL TESTING RESULTS =====")
print(test_results.round(2).to_string(index=False))


# 7. Save results
cv_results.to_csv(
    "results/final_nb_lr_cross_validation.csv",
    index=False
)

test_results.to_csv(
    "results/final_nb_lr_testing.csv",
    index=False
)

print("\nBoth models saved successfully!")