import re
import pandas as pd
from datasets import load_dataset


def clean_text(text):
    if not isinstance(text, str):
        return None

    # Remove extremely short/garbage entries
    if len(text) < 50:
        return None
    if text.strip().lower() in ["n/a", "na", "none", "unknown", "???"]:
        return None

    # Mask phone numbers
    text = re.sub(r"\b\d{10,}\b", "[PHONE]", text)

    # Mask emails
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w{2,4}\b", "[EMAIL]", text)

    return text


def preprocess_dataset(chunk, sample_size=100000):
    """Preprocess input which may be one of:
    - path (str) to a CSV file
    - a HuggingFace dataset dict-like object with a 'train' split
    - a pandas.DataFrame

    Returns a DataFrame with a `clean_text` column (or an empty DataFrame).
    """
    # Load into DataFrame depending on input type
    if isinstance(chunk, str):
        print("Loading CSV from path...")
        df = pd.read_csv(chunk)
    elif isinstance(chunk, pd.DataFrame):
        df = chunk.copy()
    elif isinstance(chunk, dict) and 'train' in chunk:
        df = pd.DataFrame(chunk['train'])
    else:
        # As a fallback, try to coerce to DataFrame
        try:
            df = pd.DataFrame(chunk)
        except Exception:
            raise ValueError("Unsupported chunk type for preprocessing")

    print("Filtering missing narratives...")
    if 'Consumer complaint narrative' not in df.columns:
        print("Input does not contain 'Consumer complaint narrative' column.")
        return pd.DataFrame(columns=['clean_text'])

    df = df[df['Consumer complaint narrative'].notna()]

    print("Cleaning text...")
    df['clean_text'] = df['Consumer complaint narrative'].apply(clean_text)
    df = df.dropna(subset=['clean_text'])

    print("Removing duplicates...")
    df = df.drop_duplicates(subset=['clean_text'])

    n = min(sample_size, len(df))
    if n <= 0:
        return pd.DataFrame(columns=['clean_text'])

    print(f"Sampling {n} rows...")
    df = df.sample(n=n, random_state=42)

    print("Done.")
    return df[['clean_text']]





