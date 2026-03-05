"""
W&B Report Experiments (Sections 2.1, 2.3 - 2.10)
Run individual experiments for the assignment report.
Usage:
    python run_experiments.py --exp 2.1 -w_p your_wandb_project
    python run_experiments.py --exp 2.3 -w_p your_wandb_project
    python run_experiments.py --exp all -w_p your_wandb_project
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import numpy as np
import wandb
from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data


def make_args(num_layers=3, hidden_size=128, activation="relu",
              optimizer="rmsprop", lr=0.001, batch_size=64,
              weight_init="xavier", weight_decay=0.0,
              loss="cross_entropy", epochs=10):
    """Build a namespace object matching what NeuralNetwork expects."""
    args = argparse.Namespace()
    args.num_layers = num_layers
    if isinstance(hidden_size, list):
        args.hidden_size = hidden_size
    else:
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


# =====================================================================
# 2.1  Data Exploration and Class Distribution (3 Marks)
# =====================================================================
def exp_data_exploration(project, dataset="mnist"):
    """Log a W&B Table with 5 sample images from each of the 10 classes."""
    print("=== 2.1 Data Exploration ===")
    X_train, y_train, _, _, _, _ = load_data(dataset)

    run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project, name=f"data_exploration_{dataset}",
                     config={"experiment": "2.1", "dataset": dataset})

    labels = np.argmax(y_train, axis=1)
    class_names = [str(i) for i in range(10)]
    if dataset == "fashion_mnist":
        class_names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                       "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

    # create wandb table with 5 samples per class
    columns = ["class_id", "class_name", "image"]
    table = wandb.Table(columns=columns)

    for cls in range(10):
        cls_indices = np.where(labels == cls)[0]
        chosen = np.random.choice(cls_indices, size=5, replace=False)
        for idx in chosen:
            img = X_train[idx].reshape(28, 28)
            table.add_data(cls, class_names[cls], wandb.Image(img))

    run.log({"sample_images": table})
    run.finish()
    print("Done.\n")


# =====================================================================
# 2.3  The Optimizer Showdown (5 Marks)
# =====================================================================
def exp_optimizer_showdown(project, dataset="mnist"):
    """Compare 4 optimizers on same architecture (3 hidden, 128, ReLU)."""
    print("=== 2.3 Optimizer Showdown ===")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(dataset)
    optimizers = {"sgd": 0.1, "momentum": 0.01, "nag": 0.01, "rmsprop": 0.001}

    for opt_name, lr in optimizers.items():
        print(f"  Training with {opt_name} (lr={lr})...")
        run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project,
                         name=f"optimizer_{opt_name}",
                         config={"experiment": "2.3", "optimizer": opt_name, "lr": lr})

        args = make_args(num_layers=3, hidden_size=128, activation="relu",
                         optimizer=opt_name, lr=lr, epochs=5)
        model = NeuralNetwork(args)
        model.train(X_train, y_train, X_val, y_val,
                    epochs=5, batch_size=64, wandb_run=run)

        test_loss, test_acc, _, _ = model.evaluate(X_test, y_test)
        run.log({"test_accuracy": test_acc, "test_loss": test_loss})
        run.finish()

    print("Done.\n")


# =====================================================================
# 2.4  Vanishing Gradient Analysis (5 Marks)
# =====================================================================
def exp_vanishing_gradient(project, dataset="mnist"):
    """Compare sigmoid vs relu gradient norms with RMSProp."""
    print("=== 2.4 Vanishing Gradient Analysis ===")
    X_train, y_train, X_val, y_val, _, _ = load_data(dataset)

    for act in ["sigmoid", "relu"]:
        print(f"  Training with {act}...")
        run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project,
                         name=f"vanishing_grad_{act}",
                         config={"experiment": "2.4", "activation": act})

        args = make_args(num_layers=4, hidden_size=128, activation=act,
                         optimizer="rmsprop", lr=0.001, epochs=5)
        model = NeuralNetwork(args)

        # log gradient norms per iteration for the first hidden layer
        iter_count = [0]

        def grad_callback(mdl, iteration, loss):
            iter_count[0] += 1
            if iter_count[0] % 50 == 0:  # log every 50 iterations
                norms = mdl.get_gradient_norms()
                log_dict = {"iteration": iteration, "loss": loss}
                for i, n in enumerate(norms[:-1]):  # skip output layer
                    log_dict[f"grad_norm_layer_{i}"] = n
                # specifically log the first hidden layer norm
                log_dict["grad_norm_first_hidden"] = norms[0]
                run.log(log_dict)

        model.train_with_logging(X_train, y_train, X_val, y_val,
                                 epochs=5, batch_size=64,
                                 wandb_run=run, iter_callback=grad_callback)
        run.finish()
        iter_count[0] = 0

    print("Done.\n")


# =====================================================================
# 2.5  The "Dead Neuron" Investigation (6 Marks)
# =====================================================================
def exp_dead_neuron(project, dataset="mnist"):
    """Monitor activations with ReLU (high lr) vs Tanh."""
    print("=== 2.5 Dead Neuron Investigation ===")
    X_train, y_train, X_val, y_val, _, _ = load_data(dataset)

    configs = [
        {"activation": "relu",  "lr": 0.1,   "name": "relu_high_lr"},
        {"activation": "tanh",  "lr": 0.001, "name": "tanh_normal_lr"},
    ]

    for cfg in configs:
        print(f"  Training {cfg['name']}...")
        run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project,
                         name=f"dead_neuron_{cfg['name']}",
                         config={"experiment": "2.5", **cfg})

        args = make_args(num_layers=3, hidden_size=128,
                         activation=cfg["activation"],
                         optimizer="rmsprop", lr=cfg["lr"], epochs=5)
        model = NeuralNetwork(args)

        iter_count = [0]

        def act_callback(mdl, iteration, loss):
            iter_count[0] += 1
            if iter_count[0] % 100 == 0:
                stats = mdl.get_activation_stats()
                log_dict = {"iteration": iteration, "loss": loss}
                for s in stats:
                    layer_i = s["layer"]
                    log_dict[f"act_mean_layer_{layer_i}"] = s["mean"]
                    log_dict[f"act_std_layer_{layer_i}"] = s["std"]
                    log_dict[f"frac_zero_layer_{layer_i}"] = s["frac_zero"]
                    log_dict[f"frac_dead_layer_{layer_i}"] = s["frac_dead"]
                # also log gradient norms
                norms = mdl.get_gradient_norms()
                for i, n in enumerate(norms[:-1]):
                    log_dict[f"grad_norm_layer_{i}"] = n
                run.log(log_dict)

        model.train_with_logging(X_train, y_train, X_val, y_val,
                                 epochs=5, batch_size=64,
                                 wandb_run=run, iter_callback=act_callback)
        run.finish()
        iter_count[0] = 0

    print("Done.\n")


# =====================================================================
# 2.6  Loss Function Comparison (4 Marks)
# =====================================================================
def exp_loss_comparison(project, dataset="mnist"):
    """Compare MSE vs cross-entropy on same architecture."""
    print("=== 2.6 Loss Function Comparison ===")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(dataset)

    for loss_fn in ["cross_entropy", "mean_squared_error"]:
        print(f"  Training with {loss_fn}...")
        run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project,
                         name=f"loss_{loss_fn}",
                         config={"experiment": "2.6", "loss": loss_fn})

        args = make_args(num_layers=3, hidden_size=128, activation="relu",
                         optimizer="rmsprop", lr=0.001, loss=loss_fn, epochs=10)
        model = NeuralNetwork(args)
        model.train(X_train, y_train, X_val, y_val,
                    epochs=10, batch_size=64, wandb_run=run)

        test_loss, test_acc, _, _ = model.evaluate(X_test, y_test)
        run.log({"test_accuracy": test_acc, "test_loss": test_loss})
        run.finish()

    print("Done.\n")


# =====================================================================
# 2.7  Global Performance Analysis (4 Marks)
# =====================================================================
def exp_performance_analysis(project, dataset="mnist"):
    """
    Train vs test accuracy comparison across multiple configs.
    Results are logged to W&B for creating overlay plots.
    """
    print("=== 2.7 Global Performance Analysis ===")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(dataset)

    configs = [
        {"num_layers": 2, "hidden_size": 64,  "activation": "relu",    "optimizer": "sgd",     "lr": 0.01},
        {"num_layers": 3, "hidden_size": 128, "activation": "relu",    "optimizer": "rmsprop", "lr": 0.001},
        {"num_layers": 4, "hidden_size": 128, "activation": "tanh",    "optimizer": "momentum","lr": 0.001},
        {"num_layers": 3, "hidden_size": 64,  "activation": "sigmoid", "optimizer": "nag",     "lr": 0.01},
        {"num_layers": 5, "hidden_size": 128, "activation": "relu",    "optimizer": "rmsprop", "lr": 0.001},
    ]

    for i, cfg in enumerate(configs):
        run_name = f"perf_{cfg['optimizer']}_{cfg['activation']}_{cfg['num_layers']}L"
        print(f"  Config {i+1}: {run_name}")

        run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project, name=run_name,
                         config={"experiment": "2.7", **cfg})

        args = make_args(**cfg, epochs=10)
        model = NeuralNetwork(args)
        history = model.train(X_train, y_train, X_val, y_val,
                              epochs=10, batch_size=64, wandb_run=run)

        test_loss, test_acc, _, _ = model.evaluate(X_test, y_test)
        final_train_acc = history["train_acc"][-1]
        run.log({
            "test_accuracy": test_acc,
            "test_loss": test_loss,
            "final_train_accuracy": final_train_acc,
            "train_test_gap": final_train_acc - test_acc,
        })
        run.finish()

    print("Done.\n")


# =====================================================================
# 2.8  Error Analysis (5 Marks)
# =====================================================================
def exp_error_analysis(project, dataset="mnist"):
    """Train best model and log confusion matrix."""
    print("=== 2.8 Error Analysis ===")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(dataset)

    run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project, name="error_analysis",
                     config={"experiment": "2.8", "dataset": dataset})

    # train a good model
    args = make_args(num_layers=3, hidden_size=128, activation="relu",
                     optimizer="rmsprop", lr=0.001, epochs=10)
    model = NeuralNetwork(args)
    model.train(X_train, y_train, X_val, y_val,
                epochs=10, batch_size=64, wandb_run=run)

    # get predictions
    _, _, preds, targets = model.evaluate(X_test, y_test)

    # log confusion matrix
    class_names = [str(i) for i in range(10)]
    if dataset == "fashion_mnist":
        class_names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                       "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(targets, preds)

    # log as wandb table
    cm_table = wandb.Table(
        columns=["True\\Pred"] + class_names,
        data=[[class_names[i]] + cm[i].tolist() for i in range(10)]
    )
    run.log({"confusion_matrix_table": cm_table})

    # also log as wandb plot
    run.log({"confusion_matrix": wandb.plot.confusion_matrix(
        y_true=targets, preds=preds, class_names=class_names)})

    # log misclassified examples
    mis_indices = np.where(preds != targets)[0]
    if len(mis_indices) > 0:
        sample_mis = np.random.choice(mis_indices, size=min(20, len(mis_indices)),
                                      replace=False)
        mis_table = wandb.Table(columns=["image", "true_label", "predicted_label"])
        for idx in sample_mis:
            img = X_test[idx].reshape(28, 28)
            mis_table.add_data(wandb.Image(img),
                               class_names[targets[idx]],
                               class_names[preds[idx]])
        run.log({"misclassified_examples": mis_table})

    run.finish()
    print("Done.\n")


# =====================================================================
# 2.9  Weight Initialization & Symmetry (7 Marks)
# =====================================================================
def exp_weight_init_symmetry(project, dataset="mnist"):
    """Compare zeros init vs xavier init, log per-neuron gradients."""
    print("=== 2.9 Weight Init & Symmetry ===")
    X_train, y_train, X_val, y_val, _, _ = load_data(dataset)

    neuron_indices = [0, 1, 2, 3, 4]  # track 5 neurons in first hidden layer

    for init_method in ["zeros", "xavier"]:
        print(f"  Training with {init_method} init...")
        run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project,
                         name=f"weight_init_{init_method}",
                         config={"experiment": "2.9", "weight_init": init_method})

        # for zeros init, we manually set all weights and biases to zero
        if init_method == "zeros":
            args = make_args(num_layers=3, hidden_size=128, activation="relu",
                             optimizer="rmsprop", lr=0.001, weight_init="random", epochs=5)
            model = NeuralNetwork(args)
            # set everything to zero
            for layer in model.layers:
                layer.W = np.zeros_like(layer.W)
                layer.b = np.zeros_like(layer.b)
        else:
            args = make_args(num_layers=3, hidden_size=128, activation="relu",
                             optimizer="rmsprop", lr=0.001, weight_init="xavier", epochs=5)
            model = NeuralNetwork(args)

        iter_count = [0]

        def init_callback(mdl, iteration, loss):
            iter_count[0] += 1
            # log every iteration for first 50, then less frequently
            if iter_count[0] <= 50 or iter_count[0] % 50 == 0:
                # get gradients for 5 neurons in the first hidden layer
                neuron_grads = mdl.get_layer_gradients_for_neurons(0, neuron_indices)
                log_dict = {"iteration": iteration, "loss": loss}
                for n_idx, grad_val in neuron_grads.items():
                    log_dict[f"grad_neuron_{n_idx}"] = grad_val
                run.log(log_dict)

        model.train_with_logging(X_train, y_train, X_val, y_val,
                                 epochs=5, batch_size=64,
                                 wandb_run=run, iter_callback=init_callback)
        run.finish()
        iter_count[0] = 0

    print("Done.\n")


# =====================================================================
# 2.10  Fashion-MNIST Transfer Challenge (5 Marks)
# =====================================================================
def exp_fashion_mnist_transfer(project):
    """Run 3 best configs from MNIST experiments on Fashion-MNIST."""
    print("=== 2.10 Fashion-MNIST Transfer ===")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data("fashion_mnist")

    # 3 optimized configurations for Fashion-MNIST (using L2 weight decay to fight overfitting)
    configs = [
        {"num_layers": 3, "hidden_size": 128, "activation": "relu",
         "optimizer": "rmsprop", "lr": 0.001, "weight_decay": 0.0001, "name": "relu_rms_wd"},
        {"num_layers": 4, "hidden_size": 128, "activation": "tanh",
         "optimizer": "rmsprop", "lr": 0.001, "weight_decay": 0.0001, "name": "tanh_rms_wd"},
        {"num_layers": 3, "hidden_size": 128, "activation": "relu",
         "optimizer": "nag", "lr": 0.01, "weight_decay": 0.0001, "name": "relu_nag_wd"},
    ]

    for cfg in configs:
        cfg_name = cfg.pop("name")
        print(f"  Training {cfg_name} on Fashion-MNIST...")

        run = wandb.init(entity="me22b196-indian-institute-of-technology-madras", project=project,
                         name=f"fmnist_{cfg_name}",
                         config={"experiment": "2.10", "dataset": "fashion_mnist", **cfg})

        args = make_args(**cfg, epochs=10)
        model = NeuralNetwork(args)
        model.train(X_train, y_train, X_val, y_val,
                    epochs=10, batch_size=64, wandb_run=run)

        test_loss, test_acc, preds, targets = model.evaluate(X_test, y_test)

        from sklearn.metrics import f1_score
        f1 = f1_score(targets, preds, average='macro')
        run.log({"test_accuracy": test_acc, "test_loss": test_loss, "test_f1": f1})

        print(f"    {cfg_name}: acc={test_acc:.4f}, f1={f1:.4f}")
        run.finish()

    print("Done.\n")


# =====================================================================
# Main - run specific or all experiments
# =====================================================================
EXPERIMENTS = {
    "2.1": ("Data Exploration", lambda p, d: exp_data_exploration(p, d)),
    "2.3": ("Optimizer Showdown", lambda p, d: exp_optimizer_showdown(p, d)),
    "2.4": ("Vanishing Gradient", lambda p, d: exp_vanishing_gradient(p, d)),
    "2.5": ("Dead Neuron", lambda p, d: exp_dead_neuron(p, d)),
    "2.6": ("Loss Comparison", lambda p, d: exp_loss_comparison(p, d)),
    "2.7": ("Performance Analysis", lambda p, d: exp_performance_analysis(p, d)),
    "2.8": ("Error Analysis", lambda p, d: exp_error_analysis(p, d)),
    "2.9": ("Weight Init Symmetry", lambda p, d: exp_weight_init_symmetry(p, d)),
    "2.10": ("Fashion-MNIST Transfer", lambda p, _: exp_fashion_mnist_transfer(p)),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run W&B report experiments")
    parser.add_argument('--exp', type=str, default='all',
                        help='Experiment to run: 2.1, 2.3-2.10, or "all"')
    parser.add_argument('-w_p', '--wandb_project', default='da6401_assignment1')
    parser.add_argument('-d', '--dataset', default='mnist',
                        choices=['mnist', 'fashion_mnist'])
    cli = parser.parse_args()

    if cli.exp == "all":
        for key in sorted(EXPERIMENTS.keys()):
            name, fn = EXPERIMENTS[key]
            print(f"\n{'='*60}")
            print(f"Running {key}: {name}")
            print(f"{'='*60}")
            fn(cli.wandb_project, cli.dataset)
    elif cli.exp in EXPERIMENTS:
        name, fn = EXPERIMENTS[cli.exp]
        fn(cli.wandb_project, cli.dataset)
    else:
        print(f"Unknown experiment: {cli.exp}")
        print(f"Available: {', '.join(sorted(EXPERIMENTS.keys()))}, or 'all'")
