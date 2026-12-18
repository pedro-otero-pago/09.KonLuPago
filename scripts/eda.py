"""Exploratory data analysis of the Severstal steel defect dataset.

Run from the project root:
    python -m scripts.eda
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.annotations import build_image_table, load_annotations
from src.config import (
    CLASS_IDS,
    FIGURES_DIR,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    OUTPUTS_DIR,
    SEED,
    TRAIN_IMAGES_DIR,
)
from src.rle import rle_decode

CLASS_COLORS = {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255), 4: (255, 255, 0)}
N_EXAMPLES = 5


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure into outputs/figures and close it."""
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved {path.name}")


def load_image(image_id: str) -> np.ndarray:
    """Read a training image as an RGB array of shape (H, W, 3)."""
    image = cv2.imread(str(TRAIN_IMAGES_DIR / image_id))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def overlay_mask(
    image: np.ndarray, mask: np.ndarray, color: tuple, alpha: float = 0.35
) -> np.ndarray:
    """Tint the masked pixels with a color and draw the mask contour."""
    out = image.copy()
    region = mask.astype(bool)
    out[region] = ((1 - alpha) * out[region] + alpha * np.array(color)).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def rle_area(rle: str) -> int:
    """Number of defect pixels in an RLE string (sum of the run lengths)."""
    return int(np.array(rle.split(), dtype=int)[1::2].sum())


def plot_class_counts(table: pd.DataFrame, summary: list) -> None:
    """Bar charts: images per class and images by number of classes."""
    per_class = [int(table[f"has_{k}"].sum()) for k in CLASS_IDS]
    by_n_classes = table["n_classes"].value_counts().sort_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    colors = [np.array(CLASS_COLORS[k]) / 255 for k in CLASS_IDS]
    bars = ax1.bar([f"Class {k}" for k in CLASS_IDS], per_class, color=colors)
    ax1.bar_label(bars)
    ax1.set_title("Images containing each defect class")
    ax1.set_ylabel("Images")

    bars = ax2.bar([str(n) for n in by_n_classes.index], by_n_classes.values, color="gray")
    ax2.bar_label(bars)
    ax2.set_title("Images by number of defect classes")
    ax2.set_xlabel("Number of classes")
    ax2.set_ylabel("Images")
    save_figure(fig, "class_counts.png")

    n_total = len(table)
    n_clean = int((table["n_classes"] == 0).sum())
    n_defective = n_total - n_clean
    summary.append("=== Image counts ===")
    summary.append(f"Total images: {n_total}")
    summary.append(f"Clean images: {n_clean} ({100 * n_clean / n_total:.1f}%)")
    summary.append(f"Defective images: {n_defective} ({100 * n_defective / n_total:.1f}%)")
    for k, count in zip(CLASS_IDS, per_class):
        summary.append(
            f"Class {k}: {count} images ({100 * count / n_defective:.1f}% of defective)"
        )
    for n, count in by_n_classes.items():
        summary.append(f"Images with {n} classes: {count}")


def plot_examples_per_class(table: pd.DataFrame) -> None:
    """One figure per class with example images and their mask overlaid."""
    for k in CLASS_IDS:
        subset = table[table[f"has_{k}"] == 1]
        sample = subset.sample(n=min(N_EXAMPLES, len(subset)), random_state=SEED)

        fig, axes = plt.subplots(len(sample), 1, figsize=(16, 2.2 * len(sample)))
        for ax, (_, row) in zip(np.atleast_1d(axes), sample.iterrows()):
            image = load_image(row["ImageId"])
            mask = rle_decode(row[f"rle_{k}"])
            ax.imshow(overlay_mask(image, mask, CLASS_COLORS[k]))
            ax.set_title(f"{row['ImageId']} | class {k} | {int(mask.sum())} px", fontsize=10)
            ax.axis("off")
        save_figure(fig, f"examples_class_{k}.png")

    clean = table[table["n_classes"] == 0].sample(n=N_EXAMPLES, random_state=SEED)
    fig, axes = plt.subplots(N_EXAMPLES, 1, figsize=(16, 2.2 * N_EXAMPLES))
    for ax, (_, row) in zip(axes, clean.iterrows()):
        ax.imshow(load_image(row["ImageId"]))
        ax.set_title(f"{row['ImageId']} | no defects", fontsize=10)
        ax.axis("off")
    save_figure(fig, "examples_clean.png")


def compute_areas(table: pd.DataFrame) -> pd.DataFrame:
    """Table with one row per (image, class) and its defect area in pixels."""
    records = []
    for k in CLASS_IDS:
        for rle in table.loc[table[f"has_{k}"] == 1, f"rle_{k}"]:
            records.append({"class": k, "area": rle_area(rle)})
    return pd.DataFrame(records)


def plot_defect_areas(areas: pd.DataFrame, summary: list) -> None:
    """Boxplot of defect area per class (log scale) and summary statistics."""
    data = [areas.loc[areas["class"] == k, "area"] for k in CLASS_IDS]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, tick_labels=[f"Class {k}" for k in CLASS_IDS])
    ax.set_yscale("log")
    ax.set_ylabel("Defect area (pixels, log scale)")
    ax.set_title("Defect area per class")
    save_figure(fig, "defect_areas.png")

    stats = areas.groupby("class")["area"].describe()[["count", "min", "50%", "mean", "max"]]
    image_pixels = IMAGE_HEIGHT * IMAGE_WIDTH
    summary.append("")
    summary.append("=== Defect area per class (pixels) ===")
    summary.append(stats.round(0).astype(int).to_string())
    for k in CLASS_IDS:
        median = stats.loc[k, "50%"]
        summary.append(f"Class {k}: median area = {100 * median / image_pixels:.2f}% of the image")


def plot_position_heatmaps(table: pd.DataFrame) -> None:
    """For each class, the fraction of its masks that cover each pixel."""
    fig, axes = plt.subplots(len(CLASS_IDS), 1, figsize=(16, 2.4 * len(CLASS_IDS)))
    for ax, k in zip(axes, CLASS_IDS):
        rles = table.loc[table[f"has_{k}"] == 1, f"rle_{k}"]
        heat = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
        for rle in rles:
            heat += rle_decode(rle)
        heat /= len(rles)

        im = ax.imshow(heat, cmap="hot", aspect="auto")
        ax.set_title(f"Class {k}: fraction of masks covering each pixel ({len(rles)} images)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.02)
    save_figure(fig, "position_heatmaps.png")


def report_overlaps(table: pd.DataFrame, summary: list) -> None:
    """Count pixels that belong to more than one class in the same image."""
    multi = table[table["n_classes"] >= 2]
    images_with_overlap = 0
    overlap_pixels = 0
    for _, row in multi.iterrows():
        stack = sum(rle_decode(row[f"rle_{k}"]).astype(np.int32) for k in CLASS_IDS)
        overlap = int((stack > 1).sum())
        if overlap > 0:
            images_with_overlap += 1
            overlap_pixels += overlap

    summary.append("")
    summary.append("=== Overlaps between classes ===")
    summary.append(f"Images with 2+ classes: {len(multi)}")
    summary.append(f"Images where two classes share pixels: {images_with_overlap}")
    summary.append(f"Total shared pixels: {overlap_pixels}")


def main() -> None:
    plt.switch_backend("Agg")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    table = build_image_table(load_annotations())
    summary = []

    plot_class_counts(table, summary)
    plot_examples_per_class(table)
    plot_defect_areas(compute_areas(table), summary)
    plot_position_heatmaps(table)
    report_overlaps(table, summary)

    text = "\n".join(summary)
    print()
    print(text)
    (OUTPUTS_DIR / "eda_summary.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()