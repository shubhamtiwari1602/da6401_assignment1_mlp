"""
W&B Hyperparameter Sweep (Section 2.2)
Performs 100+ runs sweeping over different hyperparameters.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wandb
import numpy as np
from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data
import argparse


# sweep configuration
SWEEP_CONFIG = {
    "method": "bayes",
    "metric": {"name": "val_accuracy", "goal": "maximize"},
    "parameters": {
        "num_layers": {"values": [2, 3, 4, 5]},
        "hidden_size": {"values": [32, 64, 128]},
        "activation": {"values": ["sigmoid", "tanh", "relu"]},
        "optimizer": {"values": ["sgd", "momentum", "nag", "rmsprop"]},
        "learning_rate": {"values": [0.001, 0.01, 0.1]},
        "batch_size": {"values": [32, 64]},
        "weight_init": {"values": ["random", "xavier"]},
        "weight_decay": {"values": [0.0, 0.0005]},
        "loss": {"values": ["cross_entropy", "mean_squared_error"]},
        "epochs": {"value": 10},
    },
}


def make_args(config):
    """Convert wandb config dict to a namespace that NeuralNetwork expects."""
    args = argparse.Namespace()
    args.num_layers = config["num_layers"]
    args.hidden_size = [config["hidden_size"]] * config["num_layers"]
    args.activation = config["activation"]
    args.optimizer = config["optimizer"]
    args.learning_rate = config["learning_rate"]
    args.batch_size = config["batch_size"]
    args.weight_init = config["weight_init"]
    args.weight_decay = config["weight_decay"]
    args.loss = config["loss"]
    args.epochs = config["epochs"]
    return args


def sweep_train():
    """Single training run inside a sweep agent."""
    run = wandb.init(entity="me22b196-indian-institute-of-technology-madras")
    config = dict(wandb.config)

    args = make_args(config)

    # build and train
    model = NeuralNetwork(args)
    history = model.train(
        X_train, y_train, X_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        wandb_run=run,
    )

    # log test metrics
    test_loss, test_acc, _, _ = model.evaluate(X_test, y_test)
    run.log({"test_accuracy": test_acc, "test_loss": test_loss})

    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-w_p', '--wandb_project', default='da6401_assignment1')
    parser.add_argument('-d', '--dataset', default='mnist', choices=['mnist', 'fashion_mnist'])
    parser.add_argument('--count', type=int, default=100, help='Number of sweep runs')
    cli_args = parser.parse_args()

    print(f"Loading {cli_args.dataset} data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(cli_args.dataset)
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    sweep_id = wandb.sweep(SWEEP_CONFIG, project=cli_args.wandb_project,
                           entity="me22b196-indian-institute-of-technology-madras")
    print(f"Sweep ID: {sweep_id}")
    print(f"Starting {cli_args.count} sweep runs...")
    wandb.agent(sweep_id, function=sweep_train, count=cli_args.count)

    print("Sweep complete!")
