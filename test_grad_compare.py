import sys, os
sys.path.insert(0, 'src')
import numpy as np
from ann.neural_network import NeuralNetwork
from ann.objective_functions import CrossEntropyLoss
import argparse

np.random.seed(0)

# Build exactly like the autograder might: num_layers=1, hidden_size=[3]
args = argparse.Namespace(
    num_layers=1,
    hidden_size=[3],
    activation='relu',
    optimizer='sgd',
    learning_rate=0.01,
    weight_decay=0.0,
    weight_init='random',
    loss='cross_entropy',
    epochs=1,
    batch_size=64
)

model = NeuralNetwork(args)

# Based on autograder output
X = np.ones((50, 784))
y = np.eye(10)[np.zeros(50, dtype=int)]

logits = model.forward(X)
loss = model.loss_fn.forward(logits, y)
grad_W, grad_b = model.backward(y, logits)

# Should NOT be huge numbers now, should be divided by 50 correctly
print(grad_W[-1][0, :3])
