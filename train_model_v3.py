import os
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedGroupKFold,
    cross_validate
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from text_normalization import normalize_text


# 1. Load dataset
data = pd.read_csv("dataset/expenses.csv")

# 2. Check Family_ID consistency
family_labels = data.groupby("Family_ID")["Category"].nunique()

if (family_labels > 1).any():
    raise ValueError("Some families have inconsistent labels!")

families = data[["Family_ID", "Category"]].drop_duplicates()


# 3. Identify Paracetamol families
paracetamol_ids = data.loc[
    data["Description"]
    .apply(normalize_text)
    .str.contains("paracetamol"),
    "Family_ID"
].unique()

remaining_families = families[
    ~families["Family_ID"].isin(paracetamol_ids)
]


# 4. Reproduce the previous dataset split
train_families, temp_families = train_test_split(
    remaining_families,
    test_size=0.4,
    random_state=42,
    stratify=remaining_families["Category"]
)

val_families, test_families = train_test_split(
    temp_families,
    test_size=0.5,
    random_state=42,
    stratify=temp_families["Category"]
)


# 5. Create Development and Testing sets
development_data = data[
    ~data["Family_ID"].isin(test_families["Family_ID"])
].copy()

test_data = data[
    data["Family_ID"].isin(test_families["Family_ID"])
].copy()

print("Development samples:", len(development_data))
print("Testing samples:", len(test_data))


# 6. Prepare input, target and groups
X = development_data[["Description", "Amount_MKD"]]
y = development_data["Category"]
groups = development_data["Family_ID"]


# 7. Define Cross-Validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = list(cv.split(X, y, groups))


# 8. Verify each fold
print("\nCross-Validation Folds:")

for fold, (train_idx, val_idx) in enumerate(splits, 1):

    train_groups = set(groups.iloc[train_idx])
    val_groups = set(groups.iloc[val_idx])

    overlap = len(train_groups & val_groups)

    print(
        f"Fold {fold}: "
        f"Train={len(train_idx)}, "
        f"Validation={len(val_idx)}, "
        f"Family overlap={overlap}"
    )

    assert overlap == 0


# 9. Define classifiers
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


# 10. Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro"
}

results = []


# 11. Perform Cross-Validation
for name, classifier in classifiers.items():

    preprocessor = ColumnTransformer([
        (
            "text",
            CountVectorizer(
                preprocessor=normalize_text
            ),
            "Description"
        ),
        (
            "amount",
            MinMaxScaler(clip=True),
            ["Amount_MKD"]
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=splits,
        scoring=scoring,
        error_score="raise"
    )

    print(f"\n{name}")

    for i, score in enumerate(
        scores["test_accuracy"], 1
    ):
        print(f"Fold {i}: {score * 100:.2f}%")

    results.append({
        "Model": name,

        "Mean Accuracy (%)": round(
            scores["test_accuracy"].mean() * 100, 2
        ),

        "Std Accuracy (pp)": round(
            scores["test_accuracy"].std() * 100, 2
        ),

        "Balanced Accuracy (%)": round(
            scores["test_balanced_accuracy"].mean() * 100, 2
        ),

        "Macro F1 (%)": round(
            scores["test_macro_f1"].mean() * 100, 2
        )
    })


# 12. Display and save results
results_df = pd.DataFrame(results)

print("\nCross-Validation Results:")
print(results_df.to_string(index=False))

os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/cross_validation.csv",
    index=False
)

print("\nCross-Validation completed successfully!")






# 13. Classification Error Analysis

from sklearn.model_selection import cross_val_predict

error_classifiers = {
    "Naive Bayes": MultinomialNB(),

    "Balanced Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
}

for name, classifier in error_classifiers.items():

    preprocessor = ColumnTransformer([
        (
            "text",
            CountVectorizer(
                preprocessor=normalize_text
            ),
            "Description"
        ),
        (
            "amount",
            MinMaxScaler(clip=True),
            ["Amount_MKD"]
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    predictions = cross_val_predict(
        model,
        X,
        y,
        cv=splits
    )

    analysis = development_data.copy()

    analysis["Predicted_Category"] = predictions

    errors = analysis[
        analysis["Category"] !=
        analysis["Predicted_Category"]
    ].copy()

    print(f"\n{name} - Error Analysis")

    print("Total samples:", len(analysis))
    print("Correct predictions:", len(analysis) - len(errors))
    print("Incorrect predictions:", len(errors))

    print("\nMost common classification errors:")

    print(
        errors.groupby(
            ["Category", "Predicted_Category"]
        )
        .size()
        .sort_values(ascending=False)
        .head(15)
    )

    print("\nExamples of incorrect predictions:")

    print(
        errors[[
            "Description",
            "Amount_MKD",
            "Category",
            "Predicted_Category"
        ]].head(20).to_string(index=False)
    )

    filename = name.lower().replace(" ", "_")

    errors.to_csv(
        f"results/{filename}_classification_errors.csv",
        index=False
    )

print("\nError Analysis completed successfully!")






# 14. Out of Vocabulary Analysis

print("\n===== VOCABULARY ANALYSIS =====")

oov_results = []

for fold, (train_idx, val_idx) in enumerate(splits, 1):

    train_text = X.iloc[train_idx]["Description"]
    val_text = X.iloc[val_idx]["Description"]

    vectorizer = CountVectorizer(
        preprocessor=normalize_text
    )

    vectorizer.fit(train_text)

    vocabulary = vectorizer.vocabulary_
    analyzer = vectorizer.build_analyzer()

    for idx, description in val_text.items():

        tokens = analyzer(description)

        unknown_tokens = [
            token for token in tokens
            if token not in vocabulary
        ]

        total_tokens = len(tokens)

        oov_ratio = (
            len(unknown_tokens) / total_tokens
            if total_tokens > 0 else 0
        )

        oov_results.append({
            "Fold": fold,
            "Description": description,
            "Category": y.loc[idx],
            "Family_ID": groups.loc[idx],
            "Total_Tokens": total_tokens,
            "Unknown_Tokens": len(unknown_tokens),
            "OOV_Ratio": oov_ratio,
            "Unknown_Words": ", ".join(unknown_tokens)
        })

oov_df = pd.DataFrame(oov_results)

print("Total samples:", len(oov_df))

print(
    "Samples with unknown words:",
    (oov_df["Unknown_Tokens"] > 0).sum()
)

print(
    "Samples with all words unknown:",
    (oov_df["OOV_Ratio"] == 1).sum()
)

print(
    "Mean OOV Ratio:",
    round(oov_df["OOV_Ratio"].mean() * 100, 2),
    "%"
)

print("\nOOV Ratio by category:")

print(
    (oov_df.groupby("Category")["OOV_Ratio"]
     .mean() * 100)
    .sort_values(ascending=False)
    .round(2)
)

print("\nExamples of unknown descriptions:")

print(
    oov_df[oov_df["OOV_Ratio"] == 1][[
        "Description",
        "Category",
        "Unknown_Words"
    ]].head(25).to_string(index=False)
)

oov_df.to_csv(
    "results/vocabulary_analysis.csv",
    index=False
)

print("\nVocabulary Analysis completed!")





# 15. Vectorization Experiments

from sklearn.feature_extraction.text import TfidfVectorizer

print("\n===== VECTORIZATION EXPERIMENTS =====")

vectorizers = {
    "CountVectorizer": CountVectorizer(
        preprocessor=normalize_text
    ),

    "TF-IDF": TfidfVectorizer(
        preprocessor=normalize_text
    ),

    "TF-IDF Word N-grams": TfidfVectorizer(
        preprocessor=normalize_text,
        ngram_range=(1, 2)
    ),

    "TF-IDF Character N-grams": TfidfVectorizer(
        preprocessor=normalize_text,
        analyzer="char_wb",
        ngram_range=(2, 5)
    )
}

experiment_classifiers = {
    "Naive Bayes": MultinomialNB(),

    "Balanced Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
}

vectorization_results = []

for vectorizer_name, vectorizer in vectorizers.items():

    for model_name, classifier in experiment_classifiers.items():

        preprocessor = ColumnTransformer([
            (
                "text",
                vectorizer,
                "Description"
            ),
            (
                "amount",
                MinMaxScaler(clip=True),
                ["Amount_MKD"]
            )
        ])

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        scores = cross_validate(
            model,
            X,
            y,
            cv=splits,
            scoring=scoring,
            error_score="raise"
        )

        mean_accuracy = (
            scores["test_accuracy"].mean() * 100
        )

        print(
            f"{vectorizer_name} + {model_name}: "
            f"{mean_accuracy:.2f}%"
        )

        vectorization_results.append({
            "Vectorizer": vectorizer_name,
            "Model": model_name,

            "Mean Accuracy (%)": round(
                mean_accuracy, 2
            ),

            "Std Accuracy (pp)": round(
                scores["test_accuracy"].std() * 100, 2
            ),

            "Balanced Accuracy (%)": round(
                scores["test_balanced_accuracy"].mean()
                * 100, 2
            ),

            "Macro F1 (%)": round(
                scores["test_macro_f1"].mean()
                * 100, 2
            )
        })

vectorization_df = pd.DataFrame(
    vectorization_results
).sort_values(
    "Mean Accuracy (%)",
    ascending=False
)

print("\nVectorization Experiment Results:")

print(vectorization_df.to_string(index=False))

vectorization_df.to_csv(
    "results/vectorization_experiments.csv",
    index=False
)

print("\nVectorization Experiments completed!")





# 16. Hyperparameter Tuning

from sklearn.model_selection import GridSearchCV

print("\n===== HYPERPARAMETER TUNING =====")

preprocessor = ColumnTransformer([
    (
        "text",
        TfidfVectorizer(
            preprocessor=normalize_text,
            analyzer="char_wb",
            ngram_range=(2, 5)
        ),
        "Description"
    ),
    (
        "amount",
        MinMaxScaler(clip=True),
        ["Amount_MKD"]
    )
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000
    ))
])

param_grid = {
    "preprocessor__text__ngram_range": [
        (2, 4),
        (2, 5),
        (3, 5),
        (3, 6)
    ],

    "classifier__C": [
        0.1, 1, 5, 10, 50
    ],

    "classifier__class_weight": [
        None,
        "balanced"
    ]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=splits,
    scoring=scoring,
    refit="accuracy",
    n_jobs=-1,
    verbose=1,
    error_score="raise"
)

grid_search.fit(X, y)

print("\nBest Parameters:")

print(grid_search.best_params_)

print(
    "\nBest Mean Accuracy:",
    round(grid_search.best_score_ * 100, 2),
    "%"
)

tuning_results = pd.DataFrame(
    grid_search.cv_results_
)

tuning_summary = tuning_results[[
    "param_preprocessor__text__ngram_range",
    "param_classifier__C",
    "param_classifier__class_weight",
    "mean_test_accuracy",
    "std_test_accuracy",
    "mean_test_balanced_accuracy",
    "mean_test_macro_f1"
]].copy()

metric_columns = [
    "mean_test_accuracy",
    "std_test_accuracy",
    "mean_test_balanced_accuracy",
    "mean_test_macro_f1"
]

tuning_summary[metric_columns] = (
    tuning_summary[metric_columns] * 100
).round(2)

tuning_summary = tuning_summary.sort_values(
    "mean_test_accuracy",
    ascending=False
)

print("\nTop 10 Configurations:")

print(
    tuning_summary.head(10).to_string(
        index=False
    )
)

tuning_summary.to_csv(
    "results/hyperparameter_tuning.csv",
    index=False
)

print("\nHyperparameter Tuning completed!")




# 17. Amount Feature Optimization

import numpy as np

from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler
)

print("\n===== AMOUNT FEATURE OPTIMIZATION =====")

amount_transformers = {
    "Baseline MinMax": MinMaxScaler(
        clip=True
    ),

    "Without Amount": "drop",

    "Log + MinMax": Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", MinMaxScaler(clip=True))
    ]),

    "Log + StandardScaler": Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler())
    ])
}

amount_results = []

for name, transformer in amount_transformers.items():

    preprocessor = ColumnTransformer([
        (
            "text",
            TfidfVectorizer(
                preprocessor=normalize_text,
                analyzer="char_wb",
                ngram_range=(3, 6)
            ),
            "Description"
        ),
        (
            "amount",
            transformer,
            ["Amount_MKD"]
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),

        ("classifier", LogisticRegression(
            C=5,
            class_weight="balanced",
            max_iter=2000
        ))
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=splits,
        scoring=scoring,
        error_score="raise"
    )

    accuracy = (
        scores["test_accuracy"].mean() * 100
    )

    print(f"{name}: {accuracy:.2f}%")

    amount_results.append({
        "Experiment": name,

        "Mean Accuracy (%)": round(
            accuracy, 2
        ),

        "Std Accuracy (pp)": round(
            scores["test_accuracy"].std() * 100, 2
        ),

        "Balanced Accuracy (%)": round(
            scores["test_balanced_accuracy"].mean()
            * 100, 2
        ),

        "Macro F1 (%)": round(
            scores["test_macro_f1"].mean()
            * 100, 2
        )
    })

amount_df = pd.DataFrame(
    amount_results
).sort_values(
    "Mean Accuracy (%)",
    ascending=False
)

print("\nAmount Optimization Results:")

print(amount_df.to_string(index=False))

amount_df.to_csv(
    "results/amount_optimization.csv",
    index=False
)

print("\nAmount Optimization completed!")