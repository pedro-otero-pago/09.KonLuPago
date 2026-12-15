"""Project-wide configuration: paths, seed and dataset constants."""

from pathlib import Path

# --- Paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
TRAIN_IMAGES_DIR = DATA_DIR / "train_images"
TRAIN_CSV = DATA_DIR / "train.csv"

OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
SPLITS_CSV = OUTPUTS_DIR / "splits.csv"

CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"


# --- Reproducibility ---
SEED = 42


# --- Dataset ---
NUM_CLASSES = 4
CLASS_IDS = [1, 2, 3, 4]

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 1600