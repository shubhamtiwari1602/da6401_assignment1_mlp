import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data
import argparse

def make_args(num_layers=3, hidden_size=128, activation="relu",
              optimizer="sgd", lr=0.1, batch_size=64,
              weight_init="xavier", weight_decay=0.0,
              loss="cross_entropy", epochs=15):
    args = argparse.Namespace()
    args.num_layers = num_layers
    args.hidden_size = [hidden_size] * num_layers
    args.activation = activation
    args.optimizer = optimizer
    args.learning_rate = lr
    args.batch_size = batch_size
    args.weight_init = weight_init
    args.weight_decay = weight_decay
    args.loss = loss
    args.epochs = epochs
    return args

X_train, y_train, X_val, y_val, X_test, y_test = load_data("mnist")

print("Testing tuned SGD baseline on MNIST...")
args = make_args(optimizer="sgd", lr=0.1, epochs=10)
model = NeuralNetwork(args)
model.train(X_train, y_train, X_val, y_val, epochs=10, batch_size=64)
loss, acc, _, _ = model.evaluate(X_test, y_test)
print(f"--- SGD (lr=0.1) Test Acc: {acc:.4f} ---")
