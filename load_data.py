from datasets import load_dataset
import pandas as pd

# 1. Load dataset
dataset = load_dataset("S-Labs/prompt-injection-dataset")

# 2. Convert to pandas dataframe (train split only)
df = pd.DataFrame(dataset["train"])

# 3. Show sample rows
print("\nSample Data:")
print(df.head())

# 4. Check label distribution
print("\nLabel Distribution:")
print(df["label"].value_counts())

# 5. Save to CSV
import os
os.makedirs("data", exist_ok=True)

df.to_csv("data/dataset.csv", index=False)

print("\nDataset saved to data/dataset.csv")