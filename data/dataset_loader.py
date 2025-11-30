import pandas as pd

try:
    from data.preprocess import preprocess_dataset
except (ModuleNotFoundError, ImportError):
    from preprocess import preprocess_dataset


def main():
    # Read CSV in chunks and preprocess each chunk
    chunks = pd.read_csv("data/cfpb_complaints.csv", chunksize=50000)
    dfs = []

    for chunk in chunks:
        # keep only rows with narratives
        chunk = chunk[chunk['Consumer complaint narrative'].notna()]
        processed = preprocess_dataset(chunk, sample_size=50000)
        if processed is None or processed.empty:
            continue
        dfs.append(processed[['clean_text']])

    if not dfs:
        print("No data processed.")
        return

    df = pd.concat(dfs).drop_duplicates(subset=['clean_text'])
    n = min(5000, len(df))
    df = df.sample(n=n, random_state=42)
    df.to_csv("data/clean_cfpb_5k.csv", index=False)


if __name__ == "__main__":
    main()


