import pandas as pd
import numpy as np

development = pd.read_csv("dataset/development_original.csv")
catalog = pd.read_csv("dataset/product_price_catalog_reviewed.csv")

rng = np.random.default_rng(42)

catalog["New_Amount"] = rng.integers(
    catalog["Proposed_Min"],
    catalog["Proposed_Max"] + 1
)

price_map = catalog.set_index("Family_ID")["New_Amount"]

development["Amount_MKD"] = development["Family_ID"].map(price_map)

assert development["Amount_MKD"].notna().all()

development.to_csv(
    "dataset/development_improved.csv",
    index=False
)

print("Samples:", len(development))
print("Missing prices:", development["Amount_MKD"].isna().sum())
print(development.head(10))
print("\nImproved dataset saved successfully!")