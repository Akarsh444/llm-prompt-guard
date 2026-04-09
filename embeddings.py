import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import os

# 1. Load cleaned dataset
df = pd.read_csv("data/cleaned_dataset.csv")

# 2. Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Convert text to embeddings
print("Generating embeddings...")
embeddings = model.encode(df["clean_text"].tolist(), show_progress_bar=True)

# 4. Convert to numpy array
X = np.array(embeddings)
y = df["label"].values

# 5. Save embeddings + labels
os.makedirs("data", exist_ok=True)

np.save("data/X.npy", X)
np.save("data/y.npy", y)

print("\nEmbeddings saved!")
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)