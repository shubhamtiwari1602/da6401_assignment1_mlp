"""
Inference Script
Evaluate trained models on test sets
"""

import argparse
import sys
import os
import numpy as np

# add src to path so imports work when running from src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data


def parse_arguments():
    """
    Parse command-line arguments for inference.
    Same architecture args as train.py so the model can be reconstructed.
    """
    parser = argparse.ArgumentParser(description='Run inference on test set')

    parser.add_argument('--model_path', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_model.npy'),
                        help='Path to saved model weights (.npy file)')

    parser.add_argument('-d', '--dataset', type=str, default='fashion_mnist',
                        choices=['mnist', 'fashion_mnist'],
                        help='Dataset to evaluate on (default: fashion_mnist)')

    parser.add_argument('-b', '--batch_size', type=int, default=64,
                        help='Batch size for inference (default: 64)')

    parser.add_argument('-l', '--loss', type=str, default='cross_entropy',
                        choices=['mean_squared_error', 'cross_entropy'],
                        help='Loss function (default: cross_entropy)')

    parser.add_argument('-o', '--optimizer', type=str, default='rmsprop',
                        choices=['sgd', 'momentum', 'nag', 'rmsprop'],
                        help='Optimizer (not used during inference, needed for model init)')

    parser.add_argument('-lr', '--learning_rate', type=float, default=0.001,
                        help='Learning rate (not used during inference)')

    parser.add_argument('-wd', '--weight_decay', type=float, default=0.0,
                        help='Weight decay (not used during inference)')

    parser.add_argument('-nhl', '--num_layers', type=int, default=3,
                        help='Number of hidden layers (default: 3)')

    parser.add_argument('-sz', '--hidden_size', type=int, nargs='+', default=[128, 128, 128],
                        help='Number of neurons in each hidden layer (default: 128 128 128)')

    parser.add_argument('-a', '--activation', type=str, default='relu',
                        choices=['sigmoid', 'tanh', 'relu'],
                        help='Activation function (default: relu)')

    parser.add_argument('-w_i', '--weight_init', type=str, default='xavier',
                        choices=['random', 'xavier'],
                        help='Weight initialization (not used, needed for model init)')

    parser.add_argument('-w_p', '--wandb_project', type=str, default='da6401_assignment1',
                        help='Weights and Biases project name (not used during inference)')

    parser.add_argument('-e', '--epochs', type=int, default=10,
                        help='Epochs (not used during inference, needed for model init)')

    return parser.parse_args()


def load_model(model_path):
    """
    Load trained model weights from disk.
    """
    data = np.load(model_path, allow_pickle=True).item()
    return data


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model on test data.
    Returns dictionary with logits, loss, accuracy, f1, precision, recall.
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    # forward pass on test data
    logits = model.forward(X_test)

    # compute loss
    loss = model.loss_fn.forward(logits, y_test)

    # get predictions
    preds = np.argmax(logits, axis=1)
    if y_test.ndim == 1:
        targets = y_test.astype(int)
    else:
        targets = np.argmax(y_test, axis=1)

    # compute metrics
    acc = accuracy_score(targets, preds)
    precision = precision_score(targets, preds, average='macro', zero_division=0)
    recall = recall_score(targets, preds, average='macro', zero_division=0)
    f1 = f1_score(targets, preds, average='macro', zero_division=0)

    results = {
        "logits": logits,
        "loss": float(loss),
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
    return results


def main():
    """
    Main inference function.
    Loads model, evaluates on test data, and prints metrics.
    """
    args = parse_arguments()

    print("Loading data...")
    _, _, _, _, X_test, y_test = load_data(args.dataset)
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Data stats: mean={np.mean(X_test):.4f}, std={np.std(X_test):.4f}, min={np.min(X_test):.4f}, max={np.max(X_test):.4f}")

    # load saved weights
    print(f"Loading weights from {args.model_path}...")
    weights = load_model(args.model_path)

    # deduce architecture from weights for robustness
    # weights keys are W0, b0, W1, b1...
    num_weight_matrices = sum(1 for k in weights.keys() if k.startswith('W'))
    args.num_layers = num_weight_matrices - 1  # num_hidden_layers
    
    hidden_size = []
    for i in range(args.num_layers):
        hidden_size.append(weights[f"W{i}"].shape[1])
    args.hidden_size = hidden_size
    
    print(f"Detected architecture: num_layers={args.num_layers}, hidden_size={args.hidden_size}")

    # rebuild the model with detected architecture
    print("Building model...")
    model = NeuralNetwork(args)
    model.set_weights(weights)

    print("Running evaluation...")
    results = evaluate_model(model, X_test, y_test)

    print("\n" + "=" * 40)
    print("Evaluation Results:")
    print(f"  Loss:      {results['loss']:.4f}")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1']:.4f}")
    print("=" * 40)

    print("\nEvaluation complete!")
    return results


if __name__ == '__main__':
    main()
