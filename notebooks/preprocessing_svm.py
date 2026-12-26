import numpy as np
from sklearn.model_selection import train_test_split

from preprocessing import load_images


def split_data(X, y, train_size=0.7, test_size=0.2, val_size=0.1, random_state=42):
    if min(train_size, test_size, val_size) <= 0 or abs(train_size + test_size + val_size - 1) > 1e-9:
        raise ValueError("Positive train, validation, and test sizes must sum to 1.")

    X, y = np.asarray(X), np.asarray(y)
    if len(X) != len(y):
        raise ValueError("Images and labels must have the same number of samples.")

    # Split indices first instead of copying the full image matrix twice.
    train_val_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=y
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size / (1 - test_size),
        random_state=random_state,
        stratify=y[train_val_idx],
    )
    return X[train_idx], X[val_idx], X[test_idx], y[train_idx], y[val_idx], y[test_idx]


def preprocess_svm(data_dir, image_size=(128, 128)):
    X, y = load_images(data_dir, image_size)
    return split_data(X, y)
