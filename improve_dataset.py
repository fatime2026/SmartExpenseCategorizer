import pandas as pd
import os

from sklearn.model_selection import train_test_split
from text_normalization import normalize_text

# 1. Load original dataset

data = pd.read_csv("dataset/expenses_original.csv")

os.makedirs("results", exist_ok=True)

# 2. Preserve the original family split

families = data[
    ["Family_ID", "Category"]
].drop_duplicates()

paracetamol_ids = data.loc[
    data["Description"].apply(normalize_text)
    .str.contains("paracetamol", regex=False),
    "Family_ID"
].unique()

remaining_families = families[
    ~families["Family_ID"].isin(paracetamol_ids)
]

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

# 3. Separate development and testing data

development_data = data[
    ~data["Family_ID"].isin(test_families["Family_ID"])
].copy()

test_data = data[
    data["Family_ID"].isin(test_families["Family_ID"])
].copy()

# 4. Verify family separation

overlap = set(
    development_data["Family_ID"]
).intersection(
    test_data["Family_ID"]
)

assert len(overlap) == 0

assert len(development_data) == 4325
assert len(test_data) == 1106

# 5. Save family assignments

family_split = families.copy()

family_split["Split"] = "Development"

family_split.loc[
    family_split["Family_ID"].isin(
        test_families["Family_ID"]
    ),
    "Split"
] = "Testing"

family_split.to_csv(
    "results/family_split.csv",
    index=False
)

# 6. Save separate datasets

development_data.to_csv(
    "dataset/development_original.csv",
    index=False
)

test_data.to_csv(
    "dataset/testing_original.csv",
    index=False
)

# 7. Print results

print("\n===== DATASET PREPARATION =====")

print("Total samples:", len(data))

print("Development samples:", len(development_data))
print("Testing samples:", len(test_data))

print(
    "Development families:",
    development_data["Family_ID"].nunique()
)

print(
    "Testing families:",
    test_data["Family_ID"].nunique()
)

print("Family overlap:", len(overlap))

print("\nDataset preparation completed!")




# 8. Create product price catalog

price_catalog = development_data.groupby(
    ["Family_ID", "Category"]
).agg(
    Product=("Description", "first"),
    Samples=("Amount_MKD", "count"),
    Current_Min=("Amount_MKD", "min"),
    Current_Max=("Amount_MKD", "max"),
    Current_Mean=("Amount_MKD", "mean")
).reset_index()

price_catalog["Current_Mean"] = (
    price_catalog["Current_Mean"].round(2)
)

price_catalog["Price_Ratio"] = (
    price_catalog["Current_Max"] /
    price_catalog["Current_Min"]
).round(2)

price_catalog["Proposed_Min"] = pd.NA
price_catalog["Proposed_Max"] = pd.NA
price_catalog["Price_Source"] = pd.NA

price_catalog = price_catalog.sort_values(
    ["Category", "Family_ID"]
)

price_catalog.to_csv(
    "dataset/product_price_catalog.csv",
    index=False
)

print("\n===== PRODUCT PRICE CATALOG =====")

print("Total product families:", len(price_catalog))

print("\nFamilies by category:")

print(
    price_catalog["Category"].value_counts()
)

print("\nFamilies with price ratio above 10:")

print(
    (price_catalog["Price_Ratio"] > 10).sum()
)

print("\nProduct price catalog created!")