"""
Main Training Script
Entry point for training neural networks with command-line arguments
"""

import argparse
import json
import sys
import os
import numpy as np

# add src to path so imports work when running from src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data


def parse_arguments():
    """
    Parse command-line arguments for training.
    Includes all arguments specified in the assignment.
    """
    parser = argparse.ArgumentParser(description='Train a neural network on MNIST/Fashion-MNIST')

    parser.add_argument('-d', '--dataset', type=str, default='fashion_mnist',
                        choices=['mnist', 'fashion_mnist'],
                        help='Dataset to use (default: fashion_mnist)')

    parser.add_argument('-e', '--epochs', type=int, default=10,
                        help='Number of training epochs (default: 10)')

    parser.add_argument('-b', '--batch_size', type=int, default=64,
                        help='Mini-batch size (default: 64)')

    parser.add_argument('-l', '--loss', type=str, default='cross_entropy',
                        choices=['mean_squared_error', 'cross_entropy'],
                        help='Loss function (default: cross_entropy)')

    parser.add_argument('-o', '--optimizer', type=str, default='rmsprop',
                        choices=['sgd', 'momentum', 'nag', 'rmsprop'],
                        help='Optimizer to use (default: rmsprop)')

    parser.add_argument('-lr', '--learning_rate', type=float, default=0.001,
                        help='Initial learning rate (default: 0.001)')

    parser.add_argument('-wd', '--weight_decay', type=float, default=0.0,
                        help='L2 regularization weight decay (default: 0.0)')

    parser.add_argument('-nhl', '--num_layers', type=int, default=3,
                        help='Number of hidden layers (default: 3)')

    parser.add_argument('-sz', '--hidden_size', type=int, nargs='+', default=[128, 128, 128],
                        help='Number of neurons in each hidden layer (default: 128 128 128)')

    parser.add_argument('-a', '--activation', type=str, default='relu',
                        choices=['sigmoid', 'tanh', 'relu'],
                        help='Activation function (default: relu)')

    parser.add_argument('-w_i', '--weight_init', type=str, default='xavier',
                        choices=['random', 'xavier'],
                        help='Weight initialization method (default: xavier)')

    parser.add_argument('-w_p', '--wandb_project', type=str, default='da6401_assignment1',
                        help='Weights and Biases project name')

    parser.add_argument('--model_save_path', type=str, default='best_model.npy',
                        help='Path to save the best model weights (default: best_model.npy)')

    return parser.parse_args()


def main():
    """
    Main training function.
    Loads data, builds model, trains, and saves the best model.
    """
    args = parse_arguments()

    print("=" * 50)
    print("Training Configuration:")
    print(f"  Dataset:       {args.dataset}")
    print(f"  Epochs:        {args.epochs}")
    print(f"  Batch size:    {args.batch_size}")
    print(f"  Loss:          {args.loss}")
    print(f"  Optimizer:     {args.optimizer}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Weight decay:  {args.weight_decay}")
    print(f"  Hidden layers: {args.num_layers}")
    print(f"  Hidden sizes:  {args.hidden_size}")
    print(f"  Activation:    {args.activation}")
    print(f"  Weight init:   {args.weight_init}")
    print("=" * 50)

    # load and preprocess data
    print("\nLoading data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(args.dataset)
    print(f"Training samples:   {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples:       {X_test.shape[0]}")

    # initialize wandb
    wandb_run = None
    try:
        import wandb
        wandb_run = wandb.init(
            entity="me22b196-indian-institute-of-technology-madras",
            project=args.wandb_project,
            config={
                "dataset": args.dataset,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "loss": args.loss,
                "optimizer": args.optimizer,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "num_layers": args.num_layers,
                "hidden_size": args.hidden_size,
                "activation": args.activation,
                "weight_init": args.weight_init,
            }
        )
        print("W&B initialized successfully.")
    except Exception as e:
        print(f"W&B initialization failed (continuing without it): {e}")
        wandb_run = None

    # build the model
    print("\nBuilding model...")
    model = NeuralNetwork(args)

    # train
    print("\nStarting training...")
    history = model.train(X_train, y_train, X_val, y_val,
                          epochs=args.epochs,
                          batch_size=args.batch_size,
                          wandb_run=wandb_run)

    # evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_acc, test_preds, test_targets = model.evaluate(X_test, y_test)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    # log test metrics to wandb
    if wandb_run is not None:
        wandb_run.log({"test_loss": test_loss, "test_accuracy": test_acc})

    # save best model weights
    best_weights = model.get_weights()
    np.save(args.model_save_path, best_weights)
    print(f"\nModel weights saved to {args.model_save_path}")

    # save best config as json
    config_path = os.path.join(os.path.dirname(args.model_save_path), 'best_config.json')
    config_dict = {
        "dataset": args.dataset,
        "num_layers": args.num_layers,
        "hidden_size": args.hidden_size,
        "activation": args.activation,
        "weight_init": args.weight_init,
        "loss": args.loss,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
    }
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    print(f"Config saved to {config_path}")

    # finish wandb run
    if wandb_run is not None:
        wandb_run.finish()

    print("\nTraining complete!")


if __name__ == '__main__':
    main()
