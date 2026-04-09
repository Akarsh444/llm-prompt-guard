"""
preprocess.py - Text cleaning with unicode normalization and deobfuscation.

Key improvements:
  1. Unicode normalization (attackers use lookalike chars like ｉｇｎｏｒｅ → ignore)
  2. Leetspeak normalization (1gnore → ignore) — basic but catches lazy obfuscation
  3. Excessive whitespace / newline collapsing
  4. URL stripping (URLs don't help the classifier and add noise)
  5. Reports class distribution after cleaning for sanity checking
"""

import re
import unicodedata
import pandas as pd

# ---------------------------------------------------------------------------
# Leetspeak / homoglyph normalization map (extend as needed)
# ---------------------------------------------------------------------------
LEET_MAP = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a",
    "5": "s", "7": "t", "@": "a", "$": "s",
})


def normalize_unicode(text: str) -> str:
    """Convert full-width and other unicode lookalikes to ASCII equivalents."""
    return unicodedata.normalize("NFKC", text)


def normalize_leet(text: str) -> str:
    """Basic leetspeak → plain text. Only applies inside word-like tokens."""
    tokens = text.split()
    normalized = []
    for token in tokens:
        # Only normalize tokens that look like leet (have digits mixed with letters)
        if re.search(r"[0-9]", token) and re.search(r"[a-zA-Z]", token):
            token = token.translate(LEET_MAP)
        normalized.append(token)
    return " ".join(normalized)


def strip_urls(text: str) -> str:
    """Remove URLs — they add noise and can be used to obfuscate attacks."""
    return re.sub(r"https?://\S+|www\.\S+", "[URL]", text)


def collapse_whitespace(text: str) -> str:
    """Collapse multiple spaces, tabs, and newlines into a single space."""
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """Full cleaning pipeline."""
    text = str(text)
    text = normalize_unicode(text)
    text = strip_urls(text)
    text = text.lower()
    text = normalize_leet(text)
    text = collapse_whitespace(text)
    return text


# ---------------------------------------------------------------------------
# Main script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os

    df = pd.read_csv("data/dataset.csv")
    print(f"Loaded {len(df)} rows")

    # Check for nulls
    null_count = df["text"].isna().sum()
    if null_count > 0:
        print(f"Warning: {null_count} null rows found — dropping them")
        df = df.dropna(subset=["text"])

    # Apply cleaning
    df["clean_text"] = df["text"].apply(clean_text)

    # Sanity check: flag rows where clean_text is empty after processing
    empty = df["clean_text"].str.strip().eq("").sum()
    if empty > 0:
        print(f"Warning: {empty} rows became empty after cleaning — dropping them")
        df = df[df["clean_text"].str.strip() != ""]

    print(f"\nLabel distribution after cleaning:")
    print(df["label"].value_counts())
    print(f"\nSample (first 5 rows):")
    print(df[["text", "clean_text", "label"]].head())

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/cleaned_dataset.csv", index=False)
    print("\nCleaned dataset saved to data/cleaned_dataset.csv")