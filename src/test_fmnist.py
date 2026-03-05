import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data
import argparse

def make_args(num_layers=3, hidden_size=128, activation="relu",
              optimizer="rmsprop", lr=0.001, batch_size=64,
              weight_init="xavier", weight_decay=0.0,
              loss="cross_entropy", epochs=10):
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

X_train, y_train, X_val, y_val, X_test, y_test = load_data("fashion_mnist")

configs = [
    {"num_layers": 3, "activation": "relu", "optimizer": "rmsprop", "lr": 0.001, "weight_decay": 0.0001, "name": "relu_rms_wd"},
    {"num_layers": 3, "activation": "relu", "optimizer": "nag", "lr": 0.01, "name": "relu_nag_0.01"},
    {"num_layers": 4, "activation": "tanh", "optimizer": "rmsprop", "lr": 0.001, "weight_decay": 0.0001, "name": "tanh_rms_wd"},
    {"num_layers": 4, "activation": "relu", "optimizer": "adam", "lr": 0.001, "name": "relu_adam"}, # adam isn't available, we have momentum, nag, sgd, rmsprop
]

for cfg in configs[:3]:
    name = cfg.pop("name")
    args = make_args(**cfg)
    model = NeuralNetwork(args)
    model.train(X_train, y_train, X_val, y_val, epochs=10, batch_size=64)
    loss, acc, _, _ = model.evaluate(X_test, y_test)
    print(f"--- FMNIST Config {name}: acc={acc:.4f} ---")
