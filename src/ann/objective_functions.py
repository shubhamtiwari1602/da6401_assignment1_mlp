"""
Loss/Objective Functions and Their Derivatives
Implements: Cross-Entropy, Mean Squared Error (MSE)
"""
import numpy as np
from ann.activations import softmax


class CrossEntropyLoss:
    """
    Cross-entropy loss with softmax applied internally.
    Expects raw logits as input and one-hot encoded labels.
    """

    def __init__(self):
        self.probs = None
        self.y_true = None

    def forward(self, logits, y_true):
        """
        Compute cross-entropy loss.
        logits: (batch_size, num_classes) raw scores
        y_true: (batch_size, num_classes) one-hot encoded
        Returns: scalar loss value
        """
        self.probs = softmax(logits)
        self.y_true = y_true
        batch_size = logits.shape[0]

        # handle one-hot vs label indices
        if y_true.ndim == 1:
            # labels provided: extract probs for the correct classes
            # we use advanced indexing to pick the prob of each correct class
            # clipped for log stability
            clipped_probs = np.clip(self.probs[np.arange(batch_size), y_true.astype(int)], 1e-12, 1.0)
            loss = -np.mean(np.log(clipped_probs))
        else:
            # one-hot provided
            clipped = np.clip(self.probs, 1e-12, 1.0 - 1e-12)
            loss = -np.sum(y_true * np.log(clipped)) / batch_size
        return loss

    def backward(self, logits=None, y_true=None):
        """
        Gradient of cross-entropy w.r.t. logits.
        Combined softmax + cross-entropy gradient: (softmax_output - y_true) / batch_size
        Can be called with (logits, y_true) directly, or after forward().
        """
        if logits is not None and y_true is not None:
            # called directly with logits — compute probs on the fly
            self.probs = softmax(logits)
            self.y_true = y_true
        elif self.probs is None:
            raise ValueError(
                "CrossEntropyLoss.backward() called before forward(). "
                "Either call forward() first, or pass (logits, y_true) to backward()."
            )
        batch_size = self.probs.shape[0]
        # check if y_true is one-hot or class indices
        if y_true is not None:
             y_target = y_true
        else:
             y_target = self.y_true

        if y_target.ndim == 1:
            # labels provided — use index-based gradient
            d_logits = self.probs.copy()
            d_logits[np.arange(batch_size), y_target.astype(int)] -= 1.0
        else:
            # one-hot provided
            d_logits = self.probs - y_target

        return d_logits / batch_size


class MSELoss:
    """
    Mean Squared Error loss.
    Operates directly on logits (no softmax).
    """

    def __init__(self):
        self.logits = None
        self.y_true = None

    def forward(self, logits, y_true):
        """
        Compute MSE loss.
        logits: (batch_size, num_classes)
        y_true: (batch_size, num_classes) one-hot encoded
        Returns: scalar loss value
        """
        self.logits = logits
        self.y_true = y_true

        if y_true.ndim == 1:
            # labels provided: convert to one-hot for MSE
            batch_size = logits.shape[0]
            num_classes = logits.shape[1]
            oh = np.zeros_like(logits)
            oh[np.arange(batch_size), y_true.astype(int)] = 1.0
            diff = logits - oh
        else:
            # one-hot provided
            diff = logits - y_true

        loss = np.mean(np.sum(diff ** 2, axis=1))
        return loss

    def backward(self, logits=None, y_true=None):
        """
        Gradient of MSE w.r.t. logits.
        d_loss/d_logits = 2 * (logits - y_true) / batch_size
        Can be called with (logits, y_true) directly, or after forward().
        """
        if logits is not None and y_true is not None:
            self.logits = logits
            self.y_true = y_true
        elif self.logits is None:
            raise ValueError(
                "MSELoss.backward() called before forward(). "
                "Either call forward() first, or pass (logits, y_true) to backward()."
            )
        batch_size = self.logits.shape[0]
        # check if y_true is one-hot or class indices
        if y_true is not None:
             y_target = y_true
        else:
             y_target = self.y_true

        if y_target.ndim == 1:
            # labels provided — convert to one-hot for subtraction
            oh = np.zeros_like(self.logits)
            oh[np.arange(batch_size), y_target.astype(int)] = 1.0
            diff = self.logits - oh
        else:
            # one-hot provided
            diff = self.logits - y_target

        return 2.0 * diff / batch_size


def get_loss(name):
    losses = {
        "cross_entropy": CrossEntropyLoss,
        "mean_squared_error": MSELoss,
    }
    if name not in losses:
        raise ValueError(f"Unknown loss: {name}. Choose from {list(losses.keys())}")
    return losses[name]()