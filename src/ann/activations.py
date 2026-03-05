"""
Activation Functions and Their Derivatives
Implements: ReLU, Sigmoid, Tanh, Softmax
"""
import numpy as np


def sigmoid(z):
    # clip to avoid overflow in exp
    z_safe = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_safe))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh_act(z):
    return np.tanh(z)


def tanh_derivative(z):
    t = np.tanh(z)
    return 1.0 - t ** 2


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def softmax(z):
    # subtract max for numerical stability (per sample)
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


# helper to get activation function and its derivative by name
def get_activation(name):
    activations = {
        "sigmoid": (sigmoid, sigmoid_derivative),
        "tanh": (tanh_act, tanh_derivative),
        "relu": (relu, relu_derivative),
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")
    return activations[name]