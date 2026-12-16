import os
import pandas as pd

from text_normalization import normalize_text

data = pd.read_csv("dataset/expenses.csv")

os.makedirs("results", exist_ok=True)

# 1. General dataset information
print("\n===== DATASET INFORMATION =====")

print("Dataset shape:", data.shape)
print("Unique families:", data["Family_ID"].nunique())

print("\nMissing values:")
print(data.isnull().sum())


# 2. Normalize descriptions
data["Normalized_Description"] = (
    data["Description"].apply(normalize_text)
)


# 3. Category distribution
print("\n===== CATEGORY DISTRIBUTION =====")

category_counts = data["Category"].value_counts()

print(category_counts)

print(
    "\nImbalance ratio:",
    round(category_counts.max() / category_counts.min(), 2)
)


# 4. Inconsistent labels within families
print("\n===== FAMILY LABEL CONSISTENCY =====")

family_labels = (
    data.groupby("Family_ID")["Category"].nunique()
)

inconsistent_families = family_labels[
    family_labels > 1
]

print(
    "Families with inconsistent labels:",
    len(inconsistent_families)
)


# 5. Same description with different categories
print("\n===== CONFLICTING LABELS =====")

description_labels = (
    data.groupby("Normalized_Description")
    ["Category"].nunique()
)

conflicting_descriptions = description_labels[
    description_labels > 1
]

print(
    "Descriptions with conflicting labels:",
    len(conflicting_descriptions)
)

label_conflicts = data[
    data["Normalized_Description"].isin(
        conflicting_descriptions.index
    )
]

print(
    label_conflicts[[
        "Description",
        "Category",
        "Family_ID"
    ]].head(30).to_string(index=False)
)

label_conflicts.to_csv(
    "results/label_conflicts.csv",
    index=False
)


# 6. Same description in different families
print("\n===== FAMILY GROUPING ISSUES =====")

description_families = (
    data.groupby("Normalized_Description")
    ["Family_ID"].nunique()
)

duplicate_families = description_families[
    description_families > 1
]

print(
    "Descriptions appearing in multiple families:",
    len(duplicate_families)
)

family_conflicts = data[
    data["Normalized_Description"].isin(
        duplicate_families.index
    )
]

print(
    family_conflicts[[
        "Description",
        "Category",
        "Family_ID"
    ]].head(30).to_string(index=False)
)

family_conflicts.to_csv(
    "results/family_conflicts.csv",
    index=False
)


# 7. Price distribution by category
print("\n===== PRICE DISTRIBUTION =====")

price_stats = data.groupby("Category")[
    "Amount_MKD"
].agg([
    "count",
    "min",
    "max",
    "mean",
    "median",
    "std"
]).round(2)

print(price_stats.to_string())

price_stats.to_csv(
    "results/category_price_statistics.csv"
)


# 8. Invalid prices
print("\n===== INVALID PRICES =====")

invalid_prices = data[
    data["Amount_MKD"] <= 0
]

print("Invalid prices:", len(invalid_prices))


# 9. Price variation within product families
print("\n===== FAMILY PRICE VARIATION =====")

family_prices = data.groupby("Family_ID").agg(
    Description=("Description", "first"),
    Category=("Category", "first"),
    Samples=("Amount_MKD", "count"),
    Min_Price=("Amount_MKD", "min"),
    Max_Price=("Amount_MKD", "max"),
    Mean_Price=("Amount_MKD", "mean")
)

family_prices = family_prices[
    (family_prices["Min_Price"] > 0) &
    (family_prices["Samples"] > 1)
].copy()

family_prices["Price_Ratio"] = (
    family_prices["Max_Price"] /
    family_prices["Min_Price"]
).round(2)

family_prices = family_prices.sort_values(
    "Price_Ratio",
    ascending=False
)

print(family_prices.head(20).to_string())

family_prices.to_csv(
    "results/family_price_variation.csv"
)

print("\nDataset Quality Analysis completed!")