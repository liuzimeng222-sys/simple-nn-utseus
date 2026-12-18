"""Internal preprocessing; not part of the supported public API."""
import numpy as np


def _normalize_images(images):
    if not np.all(np.isfinite(images) & (images >= 0) & (images <= 255)):
        raise ValueError('Pixel values must be finite and between 0 and 255')
    return images / np.float32(255)


def _create_validation_split(X, y, val_split=0.1, seed=42):
    if not 0 < val_split < 1:
        raise ValueError('val_split must be between zero and one')
    n_val = int(len(X) * val_split)
    if n_val < 1 or n_val >= len(X):
        raise ValueError('Both training and validation sets must be nonempty')
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(X), n_val, replace=False)
    mask = np.ones(len(X), dtype=bool)
    mask[indices] = False
    return X[mask], y[mask], X[indices], y[indices]
