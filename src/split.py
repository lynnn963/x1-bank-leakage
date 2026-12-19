"""Stratified 80/20 train/test split of data/bank_full.csv on the target.

Keeps the original row index of bank-full as column `row_id`
(the rows are in chronological order, May 2008 - Nov 2010).
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE, RAW_CSV, ROW_ID, TARGET, TEST_CSV, TEST_SIZE, TRAIN_CSV


def main() -> None:
    if not RAW_CSV.exists():
        raise SystemExit(f"{RAW_CSV} not found. Run src/download_data.py first.")

    df = pd.read_csv(RAW_CSV)
    df.insert(0, ROW_ID, df.index)

    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)

    print(f"Seed: {RANDOM_STATE}, test_size: {TEST_SIZE}, stratified on '{TARGET}'")
    for name, part in [("full", df), ("train", train), ("test", test)]:
        print(f"{name:5s}: {len(part):6d} rows, positive rate = {part[TARGET].mean():.4f}")
    print(f"Saved {TRAIN_CSV} and {TEST_CSV}")


if __name__ == "__main__":
    main()
