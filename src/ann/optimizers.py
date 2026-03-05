"""
Optimization Algorithms
Implements: SGD, Momentum, NAG, RMSProp
"""
import numpy as np


class SGD:
    """
    Vanilla stochastic gradient descent.
    Simple batch update: W = W - lr * grad
    """

    def __init__(self, lr=0.01, weight_decay=0.0):
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self, layers):
        for layer in layers:
            # add L2 regularization gradient
            grad_w = layer.grad_W + self.weight_decay * layer.W
            layer.W = layer.W - self.lr * grad_w
            layer.b = layer.b - self.lr * layer.grad_b


class Momentum:
    """
    SGD with momentum.
    Keeps a running velocity to accelerate training.
    """

    def __init__(self, lr=0.01, beta=0.9, weight_decay=0.0):
        self.lr = lr
        self.beta = beta
        self.weight_decay = weight_decay
        self.v_w = None
        self.v_b = None

    def _init_velocity(self, layers):
        self.v_w = [np.zeros_like(l.W) for l in layers]
        self.v_b = [np.zeros_like(l.b) for l in layers]

    def step(self, layers):
        if self.v_w is None:
            self._init_velocity(layers)

        for i, layer in enumerate(layers):
            grad_w = layer.grad_W + self.weight_decay * layer.W

            self.v_w[i] = self.beta * self.v_w[i] + self.lr * grad_w
            self.v_b[i] = self.beta * self.v_b[i] + self.lr * layer.grad_b

            layer.W = layer.W - self.v_w[i]
            layer.b = layer.b - self.v_b[i]


class NAG:
    """
    Nesterov Accelerated Gradient.
    Look-ahead update for better convergence.
    """

    def __init__(self, lr=0.01, beta=0.9, weight_decay=0.0):
        self.lr = lr
        self.beta = beta
        self.weight_decay = weight_decay
        self.v_w = None
        self.v_b = None

    def _init_velocity(self, layers):
        self.v_w = [np.zeros_like(l.W) for l in layers]
        self.v_b = [np.zeros_like(l.b) for l in layers]

    def step(self, layers):
        if self.v_w is None:
            self._init_velocity(layers)

        for i, layer in enumerate(layers):
            grad_w = layer.grad_W + self.weight_decay * layer.W

            v_w_prev = self.v_w[i].copy()
            v_b_prev = self.v_b[i].copy()

            self.v_w[i] = self.beta * self.v_w[i] + self.lr * grad_w
            self.v_b[i] = self.beta * self.v_b[i] + self.lr * layer.grad_b

            # nesterov update: use look-ahead correction
            layer.W = layer.W - (-self.beta * v_w_prev + (1 + self.beta) * self.v_w[i])
            layer.b = layer.b - (-self.beta * v_b_prev + (1 + self.beta) * self.v_b[i])


class RMSProp:
    """
    RMSProp optimizer.
    Adapts learning rate per-parameter using running average of squared gradients.
    """

    def __init__(self, lr=0.001, decay=0.9, eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.decay = decay
        self.eps = eps
        self.weight_decay = weight_decay
        self.cache_w = None
        self.cache_b = None

    def _init_cache(self, layers):
        self.cache_w = [np.zeros_like(l.W) for l in layers]
        self.cache_b = [np.zeros_like(l.b) for l in layers]

    def step(self, layers):
        if self.cache_w is None:
            self._init_cache(layers)

        for i, layer in enumerate(layers):
            grad_w = layer.grad_W + self.weight_decay * layer.W

            self.cache_w[i] = self.decay * self.cache_w[i] + (1 - self.decay) * grad_w ** 2
            self.cache_b[i] = self.decay * self.cache_b[i] + (1 - self.decay) * layer.grad_b ** 2

            layer.W = layer.W - self.lr * grad_w / (np.sqrt(self.cache_w[i]) + self.eps)
            layer.b = layer.b - self.lr * layer.grad_b / (np.sqrt(self.cache_b[i]) + self.eps)


def get_optimizer(name, lr=0.01, weight_decay=0.0):
    if name == "sgd":
        return SGD(lr=lr, weight_decay=weight_decay)
    elif name == "momentum":
        return Momentum(lr=lr, weight_decay=weight_decay)
    elif name == "nag":
        return NAG(lr=lr, weight_decay=weight_decay)
    elif name == "rmsprop":
        return RMSProp(lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {name}. Choose from sgd, momentum, nag, rmsprop")