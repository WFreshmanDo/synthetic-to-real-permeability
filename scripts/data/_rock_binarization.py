"""Target-porosity binarization used to prepare the rock images."""

import numpy as np

def binarize_by_target_porosity(
    grayscale: np.ndarray,
    target_porosity: float,
    pore_phase: str,
) -> np.ndarray:
    flat = grayscale.reshape(-1)
    pore_pixels = int(round(float(target_porosity) * flat.size))
    pore_pixels = max(0, min(pore_pixels, flat.size))
    if pore_phase == "dark":
        order = np.argsort(flat, kind="stable")
    else:
        order = np.argsort(-flat, kind="stable")

    binary_flat = np.zeros(flat.size, dtype=np.uint8)
    if pore_pixels:
        binary_flat[order[:pore_pixels]] = 1
    return binary_flat.reshape(grayscale.shape)
