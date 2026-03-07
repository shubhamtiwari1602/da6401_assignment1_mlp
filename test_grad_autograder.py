import sys, os
sys.path.insert(0, 'src')
import numpy as np
from ann.neural_network import NeuralNetwork
from ann.objective_functions import CrossEntropyLoss
import argparse

np.random.seed(42)

# Same as autograder Test 2 structure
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

# Force weights to typical "fixed" values
for layer in model.layers:
    layer.W = np.ones_like(layer.W) * 0.5
    layer.b = np.zeros_like(layer.b)

X = np.ones((1, 784)) * 0.1
y = np.eye(10)[[2]]

logits = model.forward(X)
loss = model.loss_fn.forward(logits, y)
grad_W, grad_b = model.backward(y, logits)

# print what our code computes
print("Student output layer grad_W:")
print(model.layers[-1].grad_W[:3, :3])

print("\nStudent first layer grad_W:")
print(model.layers[0].grad_W[:3, :3])
