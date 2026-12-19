"""Central project configuration (paths, seed, target, MLflow)."""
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

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20

# MLflow
MLFLOW_TRACKING_URI = "http://localhost:5000"
REGISTERED_MODEL_NAME = "bank_term_deposit"
