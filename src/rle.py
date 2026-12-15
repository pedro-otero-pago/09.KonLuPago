"""Run-length encoding (RLE) utilities for Severstal masks."""

import numpy as np

from src.config import IMAGE_HEIGHT, IMAGE_WIDTH


def rle_decode(rle: str, height: int = IMAGE_HEIGHT, width: int = IMAGE_WIDTH) -> np.ndarray:
    """Decode an RLE string into a binary mask of shape (height, width).

    Pixels are numbered from 1, top to bottom and then left to right
    (column-major order), as in the Severstal competition.
    An empty or missing RLE (NaN) returns an all-zero mask.
    """
    flat_mask = np.zeros(height * width, dtype=np.uint8)

    if not isinstance(rle, str) or not rle.strip():
        return flat_mask.reshape((height, width), order="F")

    numbers = np.array(rle.split(), dtype=int)
    starts = numbers[0::2] - 1
    lengths = numbers[1::2]

    for start, length in zip(starts, lengths):
        flat_mask[start:start + length] = 1

    return flat_mask.reshape((height, width), order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary mask into an RLE string (inverse of rle_decode).

    Uses the same convention as rle_decode: pixels numbered from 1,
    column-major order. An all-zero mask returns an empty string.
    """
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(str(x) for x in runs)