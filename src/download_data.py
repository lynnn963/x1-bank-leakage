"""Download UCI Bank Marketing (bank-full, id=222) and save data/bank_full.csv.

Idempotent: skips the download if the CSV exists, unless --force is given.
The target `y` is encoded as 0/1 (1 = "yes").
"""
import argparse

import pandas as pd

from config import RAW_CSV, TARGET, UCI_DATASET_ID


def download() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    repo = fetch_ucirepo(id=UCI_DATASET_ID)
    X = repo.data.features
    y_raw = repo.data.targets[TARGET].astype(str).str.strip().str.lower()
    unexpected = set(y_raw.unique()) - {"yes", "no"}
    if unexpected:
        raise ValueError(f"Unexpected target values: {unexpected}")
    df = X.copy()
    df[TARGET] = (y_raw == "yes").astype(int)
    return df


def describe(df: pd.DataFrame) -> None:
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    if "day_of_week" in df.columns:
        print("  Note: 'day_of_week' is the DAY OF MONTH (1-31), named 'day' in the original bank-full.csv.")
    print(f"Positive rate (y=1): {df[TARGET].mean():.4f}")
    print("\nNaN counts per column:")
    print(df.isna().sum().to_string())
    print("\nValue counts of 'month':")
    print(df["month"].value_counts().to_string())
    print(f"\nRows with pdays == -1 (not previously contacted): {(df['pdays'] == -1).sum()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if the CSV exists")
    args = parser.parse_args()

    if RAW_CSV.exists() and not args.force:
        print(f"{RAW_CSV} already exists, skipping download (use --force to re-download).")
        df = pd.read_csv(RAW_CSV)
    else:
        print(f"Downloading UCI dataset id={UCI_DATASET_ID} ...")
        df = download()
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(RAW_CSV, index=False)
        print(f"Saved {RAW_CSV}")
    describe(df)


if __name__ == "__main__":
    main()
