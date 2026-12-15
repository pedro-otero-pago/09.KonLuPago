"""General utilities shared across scripts."""

import random

import numpy as np
import torch

from src.config import CHECKPOINTS_DIR, FIGURES_DIR, OUTPUTS_DIR


def set_seed(seed: int) -> None:
    """Fix all random seeds so that experiments are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker so data augmentation is reproducible."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    """Return the GPU if available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs() -> None:
    """Create output folders if they do not exist yet."""
    for directory in (OUTPUTS_DIR, FIGURES_DIR, CHECKPOINTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)