"""
Data Loading and Preprocessing
Primary: keras.datasets for MNIST/Fashion-MNIST (permitted by assignment, used on autograder).
Fallback: pure-Python urllib download of IDX files (for local development without TF).
"""
import numpy as np
import os
import gzip
import struct
import urllib.request


# Cache directory for locally downloaded data
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')

_URLS = {
    'mnist': {
        'train_images': 'https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz',
        'train_labels': 'https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz',
        'test_images':  'https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz',
        'test_labels':  'https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz',
    },
    'fashion_mnist': {
        'train_images': 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz',
        'train_labels': 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz',
        'test_images':  'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz',
        'test_labels':  'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz',
    }
}


def _download_and_parse_images(url, cache_path):
    """Download (if needed) and parse an IDX image file."""
    if not os.path.exists(cache_path):
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        print(f"  Downloading {url} ...")
        urllib.request.urlretrieve(url, cache_path)
    with gzip.open(cache_path, 'rb') as f:
        magic, n, rows, cols = struct.unpack('>IIII', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols)


def _download_and_parse_labels(url, cache_path):
    """Download (if needed) and parse an IDX label file."""
    if not os.path.exists(cache_path):
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        print(f"  Downloading {url} ...")
        urllib.request.urlretrieve(url, cache_path)
    with gzip.open(cache_path, 'rb') as f:
        magic, n = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


def _load_via_urllib(dataset_name):
    """Pure-Python fallback: download IDX files directly."""
    urls = _URLS[dataset_name]
    cache = os.path.join(_CACHE_DIR, dataset_name)

    X_tr = _download_and_parse_images(
        urls['train_images'], os.path.join(cache, 'train-images.gz'))
    y_tr = _download_and_parse_labels(
        urls['train_labels'], os.path.join(cache, 'train-labels.gz'))
    X_te = _download_and_parse_images(
        urls['test_images'],  os.path.join(cache, 'test-images.gz'))
    y_te = _download_and_parse_labels(
        urls['test_labels'],  os.path.join(cache, 'test-labels.gz'))
    return (X_tr, y_tr), (X_te, y_te)


def load_data(dataset_name):
    """
    Load and preprocess MNIST or Fashion-MNIST.
    Returns: X_train, y_train, X_val, y_val, X_test, y_test
      - X arrays: float32, normalized to [0,1], flattened to (n, 784)
      - y arrays: one-hot encoded (n, 10)
    """
    if dataset_name not in ('mnist', 'fashion_mnist'):
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'mnist' or 'fashion_mnist'.")

    from sklearn.model_selection import train_test_split

    # Try keras first (available on autograder, fast and cached)
    try:
        if dataset_name == 'mnist':
            from keras.datasets import mnist
            (X_tr, y_tr), (X_te, y_te) = mnist.load_data()
        else:
            from keras.datasets import fashion_mnist
            (X_tr, y_tr), (X_te, y_te) = fashion_mnist.load_data()
    except Exception:
        # Fallback: download IDX files via urllib (no extra deps needed)
        print(f"keras unavailable — downloading {dataset_name} via urllib...")
        (X_tr, y_tr), (X_te, y_te) = _load_via_urllib(dataset_name)

    # flatten (28x28) -> (784,) and normalise to [0, 1]
    X_tr = X_tr.reshape(X_tr.shape[0], -1).astype(np.float32) / 255.0
    X_te = X_te.reshape(X_te.shape[0], -1).astype(np.float32) / 255.0

    # train/val split (90/10), stratified
    X_train, X_val, y_train_raw, y_val_raw = train_test_split(
        X_tr, y_tr, test_size=0.1, random_state=42, stratify=y_tr
    )

    # one-hot encode labels
    num_classes = 10
    y_train = np.eye(num_classes)[y_train_raw]
    y_val   = np.eye(num_classes)[y_val_raw]
    y_test  = np.eye(num_classes)[y_te]

    return X_train, y_train, X_val, y_val, X_te, y_test
