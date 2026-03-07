import sys, os
sys.path.insert(0, 'src')
import numpy as np
import argparse
from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data
from sklearn.metrics import f1_score

_, _, _, _, X_test, y_test = load_data('fashion_mnist')
weights = np.load('src/best_model.npy', allow_pickle=True).item()

# Autograder uses 10 classes, but what if the weights were trained with wrong seed?
# No, F1=0.078 is exactly what we got when evaluating fashion-mnist weights on mnist dataset.
# Let's re-verify MNIST.
_, _, _, _, X_mnist, y_mnist = load_data('mnist')
args1 = argparse.Namespace(
    num_layers=3, hidden_size=[128, 128, 128], activation='relu',
    optimizer='rmsprop', learning_rate=0.001, weight_decay=0.0,
    weight_init='xavier', loss='cross_entropy', epochs=1, batch_size=64
)
model1 = NeuralNetwork(args1)
model1.set_weights(weights)

_, _, preds, targets = model1.evaluate(X_mnist, y_mnist)
print(f"Fashion weights on MNIST test set: F1 = {f1_score(targets, preds, average='macro', zero_division=0):.4f}")

# What if autograder shuffles the dataset labels?
targets_shuffled = np.random.permutation(targets)
print(f"Shuffled targets F1 = {f1_score(targets_shuffled, preds, average='macro', zero_division=0):.4f}")

# What if autograder is using an unnormalized dataset? (0-255 instead of 0-1)
_, _, preds_unnorm, _ = model1.evaluate(X_test * 255.0, y_test)
print(f"Unnormalized Fashion-MNIST F1 = {f1_score(targets, preds_unnorm, average='macro', zero_division=0):.4f}")
