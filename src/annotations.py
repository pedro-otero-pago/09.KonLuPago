"""Load Severstal annotations and build a one-row-per-image table."""

from pathlib import Path

import pandas as pd

from src.config import CLASS_IDS, TRAIN_CSV, TRAIN_IMAGES_DIR


def load_annotations(csv_path: Path = TRAIN_CSV) -> pd.DataFrame:
    """Read the raw Severstal annotations: one row per (image, defect class)."""
    return pd.read_csv(csv_path)


def build_image_table(
    annotations: pd.DataFrame, images_dir: Path = TRAIN_IMAGES_DIR
) -> pd.DataFrame:
    """Build a table with one row per image, including images without defects.

    Columns:
        ImageId      image file name
        rle_1..rle_4 RLE string of each class, or NaN if the class is absent
        has_1..has_4 1 if the class is present in the image, else 0
        n_classes    number of defect classes in the image (0 = clean)
    """
    all_images = sorted(p.name for p in images_dir.glob("*.jpg"))

    missing = set(annotations["ImageId"]) - set(all_images)
    if missing:
        raise ValueError(
            f"{len(missing)} annotated images are missing from {images_dir}"
        )

    table = annotations.pivot(
        index="ImageId", columns="ClassId", values="EncodedPixels"
    )
    table = table.reindex(index=all_images, columns=CLASS_IDS)
    table.columns = [f"rle_{k}" for k in CLASS_IDS]
    table.index.name = "ImageId"

    for k in CLASS_IDS:
        table[f"has_{k}"] = table[f"rle_{k}"].notna().astype(int)

    has_columns = [f"has_{k}" for k in CLASS_IDS]
    table["n_classes"] = table[has_columns].sum(axis=1)

    return table.reset_index()