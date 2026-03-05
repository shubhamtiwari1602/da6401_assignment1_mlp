"""
Data Loading and Preprocessing
Handles MNIST and Fashion-MNIST datasets
Downloads directly from source to avoid heavy TensorFlow dependency.
"""
import numpy as np
import os
import gzip
import struct
import urllib.request


# URLs for MNIST and Fashion-MNIST
_DATASETS = {
    "mnist": {
        "base_url": "http://yann.lecun.com/exdb/mnist/",
        "files": {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        }
    },
    "fashion_mnist": {
        "base_url": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
        "files": {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        }
    },
}


def _download_file(url, filepath):
    """Download a file if it doesn't already exist."""
    if os.path.exists(filepath):
        return
    print(f"  Downloading {url} ...")
    urllib.request.urlretrieve(url, filepath)


def _read_images(filepath):
    """Read idx3 image file (gzipped)."""
    with gzip.open(filepath, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape(num_images, rows * cols)
    return data


def _read_labels(filepath):
    """Read idx1 label file (gzipped)."""
    with gzip.open(filepath, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


def load_data(dataset_name):
    """
    Load and preprocess the dataset.
    Downloads data files if not already cached locally.

    Returns: X_train, y_train, X_val, y_val, X_test, y_test
    All X arrays are float32 normalized to [0,1], flattened to (n, 784).
    All y arrays are one-hot encoded (n, 10).
    """
    if dataset_name not in _DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'mnist' or 'fashion_mnist'.")

    from sklearn.model_selection import train_test_split

    ds_info = _DATASETS[dataset_name]
    base_url = ds_info["base_url"]
    files = ds_info["files"]

    # create a cache directory
    cache_dir = os.path.join(os.path.expanduser("~"), ".mlp_data", dataset_name)
    os.makedirs(cache_dir, exist_ok=True)

    # download all files
    local_paths = {}
    for key, filename in files.items():
        local_path = os.path.join(cache_dir, filename)
        _download_file(base_url + filename, local_path)
        local_paths[key] = local_path

    # read the data
    X_tr = _read_images(local_paths["train_images"]).astype(np.float32) / 255.0
    y_tr = _read_labels(local_paths["train_labels"])
    X_test = _read_images(local_paths["test_images"]).astype(np.float32) / 255.0
    y_te = _read_labels(local_paths["test_labels"])

    # split training into train + validation (90/10)
    X_train, X_val, y_train_raw, y_val_raw = train_test_split(
        X_tr, y_tr, test_size=0.1, random_state=42, stratify=y_tr
    )

    # one-hot encode labels
    num_classes = 10
    y_train = np.eye(num_classes)[y_train_raw]
    y_val = np.eye(num_classes)[y_val_raw]
    y_test = np.eye(num_classes)[y_te]

    return X_train, y_train, X_val, y_val, X_test, y_test
