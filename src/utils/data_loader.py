"""
Data Loading and Preprocessing
Uses keras.datasets for MNIST/Fashion-MNIST (fast, reliable, cached automatically).
"""
import numpy as np


def load_data(dataset_name):
    """
    Load and preprocess MNIST or Fashion-MNIST using keras.datasets.
    Returns: X_train, y_train, X_val, y_val, X_test, y_test
      - X arrays: float32, normalized to [0,1], flattened to (n, 784)
      - y arrays: one-hot encoded (n, 10)
    """
    if dataset_name not in ('mnist', 'fashion_mnist'):
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'mnist' or 'fashion_mnist'.")

    from sklearn.model_selection import train_test_split

    # use keras.datasets for fast, cached download (permitted by assignment)
    if dataset_name == 'mnist':
        from keras.datasets import mnist
        (X_tr, y_tr), (X_te, y_te) = mnist.load_data()
    else:
        from keras.datasets import fashion_mnist
        (X_tr, y_tr), (X_te, y_te) = fashion_mnist.load_data()

    # flatten (28x28) -> (784,) and normalize to [0, 1]
    X_tr = X_tr.reshape(X_tr.shape[0], -1).astype(np.float32) / 255.0
    X_te = X_te.reshape(X_te.shape[0], -1).astype(np.float32) / 255.0

    # train/val split (90/10)
    X_train, X_val, y_train_raw, y_val_raw = train_test_split(
        X_tr, y_tr, test_size=0.1, random_state=42, stratify=y_tr
    )

    # one-hot encode labels
    num_classes = 10
    y_train = np.eye(num_classes)[y_train_raw]
    y_val   = np.eye(num_classes)[y_val_raw]
    y_test  = np.eye(num_classes)[y_te]

    return X_train, y_train, X_val, y_val, X_te, y_test
