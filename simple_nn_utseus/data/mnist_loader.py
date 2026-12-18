"""Load MNIST CSVs with or without a label/pixel header."""
import csv
import numpy as np
import pandas as pd
from ._preprocessing import _normalize_images, _create_validation_split


def _read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as stream:
        first = next(csv.reader(stream))
    frame = pd.read_csv(path, header=0 if first[0].strip().lower() == 'label' else None)
    if frame.shape[1] != 785 or len(frame) == 0:
        raise ValueError('MNIST CSV must contain a label and 784 pixel columns')
    labels = frame.iloc[:, 0].to_numpy(dtype=float)
    if not np.all(np.isfinite(labels) & (labels == np.floor(labels)) & (labels >= 0) & (labels <= 9)):
        raise ValueError('MNIST labels must be integers from 0 to 9')
    images = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    return _normalize_images(images), labels.astype(np.int64)


def load_mnist_from_csv(train_csv_path, test_csv_path, val_split=0.1):
    """Return train/validation/test arrays; split training rows only."""
    X, y = _read_csv(train_csv_path)
    X_test, y_test = _read_csv(test_csv_path)
    X_train, y_train, X_val, y_val = _create_validation_split(X, y, val_split)
    print(f'Training data shape: {X_train.shape}')
    print(f'Validation data shape: {X_val.shape}')
    print(f'Test data shape: {X_test.shape}')
    return X_train, y_train, X_val, y_val, X_test, y_test
