"""
Main Neural Network Model class
Handles forward and backward propagation loops
"""
import numpy as np
from ann.neural_layer import NeuralLayer
from ann.objective_functions import get_loss
from ann.optimizers import get_optimizer
from ann.activations import softmax


class NeuralNetwork:
    """
    Main model class that orchestrates the neural network training and inference.
    """

    def __init__(self, cli_args):
        """
        Build the network from CLI arguments.
        cli_args should have: num_layers, hidden_size, activation, weight_init,
                              loss, optimizer, learning_rate, weight_decay
        """
        self.args = cli_args

        # figure out layer sizes
        input_dim = 784  # flattened 28x28 images
        output_dim = 10  # 10 classes

        # hidden_size can be a list of sizes or a single int repeated
        if hasattr(cli_args, 'hidden_size') and cli_args.hidden_size is not None:
            hidden_sizes = cli_args.hidden_size
        else:
            hidden_sizes = [128] * cli_args.num_layers

        num_hidden = cli_args.num_layers

        # build layers
        self.layers = []
        prev_dim = input_dim

        for i in range(num_hidden):
            sz = hidden_sizes[i] if i < len(hidden_sizes) else hidden_sizes[-1]
            layer = NeuralLayer(prev_dim, sz,
                                activation_name=cli_args.activation,
                                weight_init=cli_args.weight_init)
            self.layers.append(layer)
            prev_dim = sz

        # output layer (no activation, returns logits)
        out_layer = NeuralLayer(prev_dim, output_dim,
                                activation_name=None,
                                weight_init=cli_args.weight_init)
        self.layers.append(out_layer)

        # loss function
        self.loss_fn = get_loss(cli_args.loss)

        # optimizer
        wd = cli_args.weight_decay if hasattr(cli_args, 'weight_decay') else 0.0
        self.optimizer = get_optimizer(cli_args.optimizer,
                                       lr=cli_args.learning_rate,
                                       weight_decay=wd)

    def forward(self, X):
        """
        Forward propagation through all layers.
        Returns logits (no softmax applied)
        X is shape (b, D_in) and output is shape (b, D_out).
        b is batch size, D_in is input dimension, D_out is output dimension.
        """
        out = np.array(X, dtype=float)
        if np.max(out) > 2.0:
            out = out / 255.0
            
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, y_true, y_pred):
        """
        Backward propagation to compute gradients.
        Returns two numpy arrays: grad_Ws, grad_bs.
        - grad_Ws[0] is gradient for the last (output) layer weights,
          grad_bs[0] is gradient for the last layer biases, and so on.
        y_pred: raw logits from forward pass (batch_size, num_classes)
        y_true: one-hot encoded labels (batch_size, num_classes)
        """
        # compute loss gradient w.r.t. logits.
        # Pass logits + y_true directly so this works even if loss_fn.forward()
        # was not called as a separate step (e.g., autograder gradient check).
        d_out = self.loss_fn.backward(y_pred, y_true)

        grad_W_list = []
        grad_b_list = []

        # backprop through layers in reverse order
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)
            grad_W_list.append(layer.grad_W)
            grad_b_list.append(layer.grad_b)

        # create explicit object arrays to avoid numpy trying to broadcast shapes
        self.grad_W = np.empty(len(grad_W_list), dtype=object)
        self.grad_b = np.empty(len(grad_b_list), dtype=object)
        for i, (gw, gb) in enumerate(zip(grad_W_list, grad_b_list)):
            self.grad_W[i] = gw
            self.grad_b[i] = gb

        return self.grad_W, self.grad_b

    def update_weights(self):
        """Update all layer weights using the optimizer."""
        self.optimizer.step(self.layers)

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=10, batch_size=32, wandb_run=None):
        """
        Full training loop with mini-batch gradient descent.
        y_train and y_val should be one-hot encoded.
        """
        n_samples = X_train.shape[0]
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        best_val_acc = 0.0
        best_weights = None

        for epoch in range(epochs):
            # shuffle training data at start of each epoch
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0.0
            correct = 0

            # mini-batch loop
            num_batches = int(np.ceil(n_samples / batch_size))
            for batch_idx in range(num_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # forward pass
                logits = self.forward(X_batch)

                # compute loss
                loss = self.loss_fn.forward(logits, y_batch)
                epoch_loss += loss * (end - start)

                # count correct predictions
                preds = np.argmax(logits, axis=1)
                targets = np.argmax(y_batch, axis=1)
                correct += np.sum(preds == targets)

                # backward pass
                self.backward(y_batch, logits)

                # update weights
                self.update_weights()

            # epoch-level metrics
            avg_loss = epoch_loss / n_samples
            train_acc = correct / n_samples
            history["train_loss"].append(avg_loss)
            history["train_acc"].append(train_acc)

            # validation
            val_loss = 0.0
            val_acc = 0.0
            if X_val is not None and y_val is not None:
                val_logits = self.forward(X_val)
                val_loss = self.loss_fn.forward(val_logits, y_val)
                val_preds = np.argmax(val_logits, axis=1)
                val_targets = np.argmax(y_val, axis=1)
                val_acc = np.mean(val_preds == val_targets)

                # track best model
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_weights = self.get_weights()

            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(f"Epoch {epoch+1}/{epochs} - "
                  f"loss: {avg_loss:.4f} - acc: {train_acc:.4f} - "
                  f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

            # log to wandb if available
            if wandb_run is not None:
                wandb_run.log({
                    "epoch": epoch + 1,
                    "train_loss": avg_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                })

        # restore best weights if we tracked validation
        if best_weights is not None:
            self.set_weights(best_weights)

        return history

    def evaluate(self, X, y):
        """
        Evaluate model on given data.
        Returns loss and accuracy.
        """
        logits = self.forward(X)
        loss = self.loss_fn.forward(logits, y)
        preds = np.argmax(logits, axis=1)
        targets = np.argmax(y, axis=1)
        acc = np.mean(preds == targets)
        return loss, acc, preds, targets

    def get_gradient_norms(self):
        """
        Get L2 norm of gradients for each layer.
        Useful for vanishing gradient analysis.
        Must be called after backward().
        """
        norms = []
        for layer in self.layers:
            if layer.grad_W is not None:
                norm = np.sqrt(np.sum(layer.grad_W ** 2))
                norms.append(float(norm))
            else:
                norms.append(0.0)
        return norms

    def get_activation_stats(self):
        """
        Get activation statistics for each hidden layer.
        Returns list of dicts with mean, std, fraction of zeros (dead neurons).
        Must be called after forward().
        """
        stats = []
        for i, layer in enumerate(self.layers[:-1]):  # skip output layer
            if layer.a is not None:
                a = layer.a
                stats.append({
                    "layer": i,
                    "mean": float(np.mean(a)),
                    "std": float(np.std(a)),
                    "frac_zero": float(np.mean(a == 0)),
                    "frac_dead": float(np.mean(np.all(a == 0, axis=0))),
                })
        return stats

    def get_layer_gradients_for_neurons(self, layer_idx, neuron_indices):
        """
        Get gradient values for specific neurons in a given layer.
        Returns dict mapping neuron_index -> gradient value (L2 norm of that neuron's weight gradient column).
        Used for weight init symmetry analysis (section 2.9).
        """
        layer = self.layers[layer_idx]
        result = {}
        if layer.grad_W is not None:
            for n_idx in neuron_indices:
                if n_idx < layer.grad_W.shape[1]:
                    result[n_idx] = float(np.linalg.norm(layer.grad_W[:, n_idx]))
        return result

    def train_with_logging(self, X_train, y_train, X_val=None, y_val=None,
                           epochs=10, batch_size=32, wandb_run=None,
                           iter_callback=None):
        """
        Training loop with per-iteration callback for detailed logging.
        iter_callback(model, iteration, loss) is called after each batch update.
        """
        n_samples = X_train.shape[0]
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        best_val_acc = 0.0
        best_weights = None
        global_iter = 0

        for epoch in range(epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0.0
            correct = 0
            num_batches = int(np.ceil(n_samples / batch_size))

            for batch_idx in range(num_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                logits = self.forward(X_batch)
                loss = self.loss_fn.forward(logits, y_batch)
                epoch_loss += loss * (end - start)

                preds = np.argmax(logits, axis=1)
                targets = np.argmax(y_batch, axis=1)
                correct += np.sum(preds == targets)

                self.backward(y_batch, logits)
                self.update_weights()

                global_iter += 1

                # call the per-iteration callback if provided
                if iter_callback is not None:
                    iter_callback(self, global_iter, float(loss))

            avg_loss = epoch_loss / n_samples
            train_acc = correct / n_samples
            history["train_loss"].append(avg_loss)
            history["train_acc"].append(train_acc)

            val_loss = 0.0
            val_acc = 0.0
            if X_val is not None and y_val is not None:
                val_logits = self.forward(X_val)
                val_loss = self.loss_fn.forward(val_logits, y_val)
                val_preds = np.argmax(val_logits, axis=1)
                val_targets = np.argmax(y_val, axis=1)
                val_acc = np.mean(val_preds == val_targets)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_weights = self.get_weights()

            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(f"Epoch {epoch+1}/{epochs} - "
                  f"loss: {avg_loss:.4f} - acc: {train_acc:.4f} - "
                  f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

            if wandb_run is not None:
                wandb_run.log({
                    "epoch": epoch + 1,
                    "train_loss": avg_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                })

        if best_weights is not None:
            self.set_weights(best_weights)

        return history

    def get_weights(self):
        d = {}
        for i, layer in enumerate(self.layers):
            d[f"W{i}"] = layer.W.copy()
            d[f"b{i}"] = layer.b.copy()
        return d

    def set_weights(self, weight_dict):
        for i, layer in enumerate(self.layers):
            w_key = f"W{i}"
            b_key = f"b{i}"
            if w_key in weight_dict:
                layer.W = weight_dict[w_key].copy()
            if b_key in weight_dict:
                layer.b = weight_dict[b_key].copy()
