import joblib

import matplotlib.pyplot as plt
import os

from sklearn.metrics import ConfusionMatrixDisplay

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import balanced_accuracy_score

import pandas as pd
from sklearn.model_selection import train_test_split
from text_normalization import normalize_text

# 1. Load dataset
data = pd.read_csv("dataset/expenses.csv")

print("Dataset shape:", data.shape)
print("\nCategory distribution:")
print(data["Category"].value_counts())


# 2. Group products by Family_ID
families = data[["Family_ID", "Category"]].drop_duplicates()


# 3. Find Paracetamol families
paracetamol_ids = data.loc[
    data["Description"]
    .apply(normalize_text)
    .str.contains("paracetamol"),
    "Family_ID"
].unique()

required_families = families[
    families["Family_ID"].isin(paracetamol_ids)
]

remaining_families = families[
    ~families["Family_ID"].isin(paracetamol_ids)
]


# 4. Split into 60% Training and 40% Temporary
train_families, temp_families = train_test_split(
    remaining_families,
    test_size=0.4,
    random_state=42,
    stratify=remaining_families["Category"]
)

# Include Paracetamol families in Training
train_families = pd.concat(
    [train_families, required_families],
    ignore_index=True
)


# 5. Split Temporary into Validation and Testing
val_families, test_families = train_test_split(
    temp_families,
    test_size=0.5,
    random_state=42,
    stratify=temp_families["Category"]
)


# 6. Create the three datasets
train_data = data[
    data["Family_ID"].isin(train_families["Family_ID"])
]

val_data = data[
    data["Family_ID"].isin(val_families["Family_ID"])
]

test_data = data[
    data["Family_ID"].isin(test_families["Family_ID"])
]


# 7. Print dataset sizes
print("\nTraining samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Testing samples:", len(test_data))

print("\nTraining percentage:",
      round(len(train_data) / len(data) * 100, 2), "%")

print("Validation percentage:",
      round(len(val_data) / len(data) * 100, 2), "%")

print("Testing percentage:",
      round(len(test_data) / len(data) * 100, 2), "%")


# 8. Check category distribution
print("\nTraining categories:")
print(train_data["Category"].value_counts())

print("\nValidation categories:")
print(val_data["Category"].value_counts())

print("\nTesting categories:")
print(test_data["Category"].value_counts())


# 9. Check Family overlap
train_ids = set(train_families["Family_ID"])
val_ids = set(val_families["Family_ID"])
test_ids = set(test_families["Family_ID"])

print("\nFamily overlap:")
print("Train - Validation:", len(train_ids & val_ids))
print("Train - Test:", len(train_ids & test_ids))
print("Validation - Test:", len(val_ids & test_ids))


# 10. Check Paracetamol in each set
print("\nParacetamol in each set:")

for name, subset in [
    ("Training", train_data),
    ("Validation", val_data),
    ("Testing", test_data)
]:
    matches = subset[
        subset["Description"]
        .apply(normalize_text)
        .str.contains("paracetamol")
    ]

    print(f"\n{name}:")
    print(matches[["Description", "Category"]])


# 11. Prepare input and target
X_train = train_data["Description"]
y_train = train_data["Category"]

X_val = val_data["Description"]
y_val = val_data["Category"]

X_test = test_data["Description"]
y_test = test_data["Category"]


# 12. Define models
classifiers = {
    "Naive Bayes": MultinomialNB(),

    "Balanced Naive Bayes": MultinomialNB(
        fit_prior=False
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Balanced Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
}


# 13. Train and evaluate models
results = []
trained_models = {}

for name, classifier in classifiers.items():

    model = Pipeline([
        ("vectorizer", CountVectorizer(
            preprocessor=normalize_text
        )),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    results.append({
        "Model": name,
        "Accuracy (%)": round(
            accuracy_score(y_val, predictions) * 100, 2
        ),
        "Balanced Accuracy (%)": round(
            balanced_accuracy_score(y_val, predictions) * 100, 2
        ),
        "Macro F1 (%)": round(
            f1_score(y_val, predictions, average="macro") * 100, 2
        )
    })

    trained_models[name] = model


# 14. Display results
results_df = pd.DataFrame(results)

print("\nModel comparison - Validation Set:")
print(results_df.to_string(index=False))




# 15. Feature Ablation Study
experiments = {
    "All Features": [
        "Description", "Amount_MKD", "Language"
    ],
    "Without Amount": [
        "Description", "Language"
    ],
    "Without Description": [
        "Amount_MKD", "Language"
    ],
    "Without Language": [
        "Description", "Amount_MKD"
    ],
    "Only Description": [
        "Description"
    ],
    "Only Amount": [
        "Amount_MKD"
    ],
    "Only Language": [
        "Language"
    ]
}

ablation_results = []
ablation_models = {}

for experiment_name, features in experiments.items():

    transformers = []

    if "Description" in features:
        transformers.append((
            "text",
            CountVectorizer(
                preprocessor=normalize_text
            ),
            "Description"
        ))

    if "Amount_MKD" in features:
        transformers.append((
            "amount",
            MinMaxScaler(clip=True),
            ["Amount_MKD"]
        ))

    if "Language" in features:
        transformers.append((
            "language",
            OneHotEncoder(handle_unknown="ignore"),
            ["Language"]
        ))

    classifiers = {
        "Naive Bayes": MultinomialNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    }

    for model_name, classifier in classifiers.items():

        model = Pipeline([
            ("preprocessor", ColumnTransformer(
                transformers
            )),
            ("classifier", classifier)
        ])

        model.fit(
            train_data[features],
            y_train
        )

        predictions = model.predict(
            val_data[features]
        )

        ablation_results.append({
            "Experiment": experiment_name,
            "Algorithm": model_name,

            "Accuracy (%)": round(
                accuracy_score(y_val, predictions)
                * 100, 2
            ),

            "Balanced Accuracy (%)": round(
                balanced_accuracy_score(
                    y_val, predictions
                ) * 100, 2
            ),

            "Macro F1 (%)": round(
                f1_score(
                    y_val,
                    predictions,
                    average="macro"
                ) * 100, 2
            )
        })

        ablation_models[
            (experiment_name, model_name)
        ] = model


# 16. Display ablation results
ablation_df = pd.DataFrame(ablation_results)

print("\nFeature Ablation Study:")
print(ablation_df.to_string(index=False))

# 17. Date Feature Extraction

for subset in [train_data, val_data, test_data]:

    dates = pd.to_datetime(subset["Date"])

    subset.loc[:, "Month"] = dates.dt.month
    subset.loc[:, "Day"] = dates.dt.day
    subset.loc[:, "DayOfWeek"] = dates.dt.dayofweek


# 18. Date Ablation Study

date_experiments = {
    "With Date": [
        "Description", "Amount_MKD", "Language",
        "Month", "Day", "DayOfWeek"
    ],

    "Without Date": [
        "Description", "Amount_MKD", "Language"
    ],

    "Only Date": [
        "Month", "Day", "DayOfWeek"
    ]
}

date_results = []
date_models = {}

for experiment_name, features in date_experiments.items():

    transformers = []

    if "Description" in features:
        transformers.append((
            "text",
            CountVectorizer(
                preprocessor=normalize_text
            ),
            "Description"
        ))

    if "Amount_MKD" in features:
        transformers.append((
            "amount",
            MinMaxScaler(clip=True),
            ["Amount_MKD"]
        ))

    if "Language" in features:
        transformers.append((
            "language",
            OneHotEncoder(handle_unknown="ignore"),
            ["Language"]
        ))

    if "Month" in features:
        transformers.append((
            "date",
            OneHotEncoder(handle_unknown="ignore"),
            ["Month", "Day", "DayOfWeek"]
        ))

    classifiers = {
        "Naive Bayes": MultinomialNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    }

    for model_name, classifier in classifiers.items():

        model = Pipeline([
            ("preprocessor", ColumnTransformer(
                transformers
            )),
            ("classifier", classifier)
        ])

        model.fit(train_data[features], y_train)

        predictions = model.predict(val_data[features])

        date_results.append({
            "Experiment": experiment_name,
            "Algorithm": model_name,

            "Accuracy (%)": round(
                accuracy_score(y_val, predictions)
                * 100, 2
            ),

            "Balanced Accuracy (%)": round(
                balanced_accuracy_score(
                    y_val, predictions
                ) * 100, 2
            ),

            "Macro F1 (%)": round(
                f1_score(
                    y_val,
                    predictions,
                    average="macro"
                ) * 100, 2
            )
        })

        date_models[
            (experiment_name, model_name)
        ] = model


# 19. Display Date Ablation Results
date_df = pd.DataFrame(date_results)

print("\nDate Ablation Study:")
print(date_df.to_string(index=False))


# 20. Select final models

final_features = ["Description", "Amount_MKD"]

final_models = {
    "Naive Bayes": ablation_models[
        ("Without Language", "Naive Bayes")
    ],

    "Logistic Regression": ablation_models[
        ("Without Language", "Logistic Regression")
    ]
}


# 21. Final evaluation on Testing Set

final_results = []

for name, model in final_models.items():

    predictions = model.predict(
        test_data[final_features]
    )

    final_results.append({
        "Model": name,

        "Accuracy (%)": round(
            accuracy_score(y_test, predictions)
            * 100, 2
        ),

        "Balanced Accuracy (%)": round(
            balanced_accuracy_score(
                y_test, predictions
            ) * 100, 2
        ),

        "Macro F1 (%)": round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ) * 100, 2
        )
    })

    print(f"\n{name} - Classification Report:")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


# 22. Display final results

final_df = pd.DataFrame(final_results)

print("\nFinal Model Comparison - Testing Set:")
print(final_df.to_string(index=False))


# 23. Create results folder

os.makedirs("results", exist_ok=True)


# 24. Confusion Matrix

for name, model in final_models.items():

    predictions = model.predict(
        test_data[final_features]
    )

    labels = model.classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    fig, ax = plt.subplots(figsize=(14, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        values_format="d"
    )

    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"results/{filename}_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)


# 25. Save experiment results

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

ablation_df.to_csv(
    "results/feature_ablation.csv",
    index=False
)

date_df.to_csv(
    "results/date_ablation.csv",
    index=False
)

final_df.to_csv(
    "results/final_comparison.csv",
    index=False
)

print("\nAll results saved successfully!")


# 26. Save final models

os.makedirs("models", exist_ok=True)

joblib.dump(
    final_models["Naive Bayes"],
    "models/naive_bayes_v2.pkl"
)

joblib.dump(
    final_models["Logistic Regression"],
    "models/logistic_regression_v2.pkl"
)

print("\nFinal models saved successfully!")

# 27. Practical product testing

sample = pd.DataFrame({
    "Description": ["ПАРАЦЕТАМОЛ"],
    "Amount_MKD": [100]
})

for name, model in final_models.items():

    prediction = model.predict(sample)[0]

    print(f"{name}: {prediction}")