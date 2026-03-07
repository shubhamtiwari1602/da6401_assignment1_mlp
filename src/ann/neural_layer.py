"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation
"""
import numpy as np
from ann.activations import get_activation


class NeuralLayer:
    """
    Single fully connected layer.
    Stores weights, biases, and computes forward/backward passes.
    """

    def __init__(self, n_in, n_out, activation_name=None, weight_init="xavier"):
        """
        n_in: number of input features
        n_out: number of output neurons
        activation_name: 'sigmoid', 'tanh', 'relu', or None (linear/output layer)
        weight_init: 'random' or 'xavier'
        """
        # initialize weights
        if weight_init == "xavier":
            scale = np.sqrt(2.0 / (n_in + n_out))
            self.W = np.random.randn(n_in, n_out) * scale
        else:
            # small random initialization
            self.W = np.random.randn(n_in, n_out) * 0.01

        self.b = np.zeros((1, n_out))

        # activation
        self.activation_name = activation_name
        if activation_name is not None:
            self.act_fn, self.act_deriv = get_activation(activation_name)
        else:
            self.act_fn = None
            self.act_deriv = None

        # cached values for backprop
        self.input = None
        self.z = None  # pre-activation
        self.a = None  # post-activation

        # gradients (set during backward)
        self.grad_W = None
        self.grad_b = None

    def forward(self, X):
        """
        Forward pass: z = X @ W + b, then a = activation(z)
        X shape: (batch_size, n_in)
        Returns: (batch_size, n_out)
        """
        self.input = X
        self.z = X @ self.W + self.b

        if self.act_fn is not None:
            self.a = self.act_fn(self.z)
        else:
            # no activation (output layer returns logits)
            self.a = self.z

        return self.a

    def backward(self, d_out):
        """
        Backward pass.
        d_out: gradient flowing in from the layer above (shape: batch_size x n_out)
        Returns: gradient to pass to the layer below (shape: batch_size x n_in)
        """
        batch_size = self.input.shape[0]

        # apply activation derivative if this layer has an activation
        if self.act_deriv is not None:
            d_z = d_out * self.act_deriv(self.z)
        else:
            d_z = d_out

        # compute gradients for weights and biases
        # Do not divide by batch_size here; the loss gradient (d_out)
        # already incorporates the 1/N factor if the loss is a mean.
        self.grad_W = self.input.T @ d_z
        self.grad_b = np.sum(d_z, axis=0, keepdims=True)

        # gradient to propagate to previous layer
        d_prev = d_z @ self.W.T

        return d_prev