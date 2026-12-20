"""Central project configuration (paths, seed, target, MLflow)."""
import os
from pathlib import Path

# Paths (OS-independent, relative to the project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "bank_full.csv"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
REPORT_DIR = PROJECT_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"

# Dataset
UCI_DATASET_ID = 222  # Bank Marketing (bank-full)
TARGET = "y"          # 1 = client subscribed a term deposit ("yes"), 0 = "no"
ROW_ID = "row_id"     # original row index of bank-full (preserves the time order)

# Features (raw column names; day_of_week is the DAY OF MONTH 1-31, treated as numeric;
# pdays keeps -1 = "never contacted"; NaN = "unknown" is left missing, not imputed)
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "poutcome",
]
NUMERIC_FEATURES = [
    "age", "balance", "day_of_week", "duration", "campaign", "pdays", "previous",
]
ALL_FEATURES = [
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "contact", "day_of_week", "month", "duration", "campaign", "pdays", "previous",
    "poutcome",
]  # original column order
LEAK_FEATURE = "duration"  # call length: only known AFTER the call -> target leakage

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
SPLIT_DESCRIPTION = "stratified 80/20 train/test split on y, random_state=42"

# Model: identical hyperparameters for model A (with duration) and B (without)
HGB_PARAMS = {
    "learning_rate": 0.1,
    "max_iter": 300,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 10,
    "scoring": "loss",
}
N_BOOTSTRAP = 1000  # resamples for the test-AUC 95% CI (seeded with RANDOM_STATE)

# MLflow
# Overridable by environment (the api container uses http://mlflow:5000)
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "x1-bank-leakage"
REGISTERED_MODEL_NAME = "bank_term_deposit"
ALIAS_LEAKY = "leaky"        # model A: all 16 features, includes duration
ALIAS_CHAMPION = "champion"  # model B: without duration (deployable)
