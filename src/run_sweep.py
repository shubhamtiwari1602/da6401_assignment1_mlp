"""
Standalone W&B Sweep Runner
Runs 100+ sweep runs for Section 2.2
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wandb
import numpy as np
from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data
import argparse
import time

# Load data once
print("Loading mnist data...", flush=True)
X_train, y_train, X_val, y_val, X_test, y_test = load_data('mnist')
print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}", flush=True)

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

RUN_COUNT = 0

def make_args(config):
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
    global RUN_COUNT
    RUN_COUNT += 1
    start = time.time()
    
    run = wandb.init(entity="me22b196-indian-institute-of-technology-madras")
    config = dict(wandb.config)
    print(f"\n[Run {RUN_COUNT}/100] Config: opt={config.get('optimizer')}, act={config.get('activation')}, "
          f"lr={config.get('learning_rate')}, layers={config.get('num_layers')}, "
          f"sz={config.get('hidden_size')}, init={config.get('weight_init')}", flush=True)
    
    try:
        args = make_args(config)
        model = NeuralNetwork(args)
        history = model.train(
            X_train, y_train, X_val, y_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            wandb_run=run,
        )
        
        test_loss, test_acc, _, _ = model.evaluate(X_test, y_test)
        run.log({"test_accuracy": test_acc, "test_loss": test_loss})
        elapsed = time.time() - start
        print(f"  -> Test acc: {test_acc:.4f}, Time: {elapsed:.1f}s", flush=True)
    except Exception as e:
        print(f"  -> ERROR: {e}", flush=True)
    
    run.finish()

# Create new sweep
sweep_id = wandb.sweep(SWEEP_CONFIG, project="da6401_assignment1",
                       entity="me22b196-indian-institute-of-technology-madras")
print(f"Sweep ID: {sweep_id}", flush=True)
print(f"Starting 100 sweep runs...", flush=True)

wandb.agent(sweep_id, function=sweep_train, count=100)
print("\nSweep complete!", flush=True)
