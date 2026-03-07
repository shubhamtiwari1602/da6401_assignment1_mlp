"""Quick local test: verifies imports from parent folder and runs 1 epoch, no W&B."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("Testing imports from parent folder...")
from ann.neural_network import NeuralNetwork
from ann.activations import get_activation
from ann.objective_functions import get_loss
from ann.optimizers import get_optimizer
from utils.data_loader import load_data
import numpy as np, argparse
print("OK: all imports work from parent folder\n")

# Build a tiny model
args = argparse.Namespace(
    num_layers=2, hidden_size=[64, 64], activation='relu',
    weight_init='xavier', loss='cross_entropy', optimizer='rmsprop',
    learning_rate=0.001, weight_decay=0.0
)
model = NeuralNetwork(args)

# Forward pass
x = np.random.randn(4, 784).astype(np.float32)
logits = model.forward(x)
print(f"Forward pass: {x.shape} -> logits {logits.shape}  ✓")
assert logits.shape == (4, 10), "Wrong output shape!"

# Backward pass - check grad_W and grad_b exist
y = np.eye(10)[[0,1,2,3]]
loss = model.loss_fn.forward(logits, y)
model.backward(y, logits)
for i, layer in enumerate(model.layers):
    assert layer.grad_W is not None, f"Layer {i} grad_W is None!"
    assert layer.grad_b is not None, f"Layer {i} grad_b is None!"
    print(f"Layer {i}: grad_W shape={layer.grad_W.shape}, grad_b shape={layer.grad_b.shape}  ✓")
print(f"Loss: {loss:.4f}  ✓\n")

# get/set weights
w = model.get_weights()
model.set_weights(w)
print(f"get_weights/set_weights: OK  ✓\n")

# Train for 1 epoch on random data (no download needed)
print("Training 1 epoch on random data (no download needed)...")
X_fake = np.random.randn(500, 784).astype(np.float32)
y_fake = np.eye(10)[np.random.randint(0, 10, 500)]
history = model.train(X_fake, y_fake, epochs=1, batch_size=32)
print(f"1 epoch done. Train loss={history['train_loss'][-1]:.4f}  ✓\n")

print("="*50)
print("ALL CHECKS PASSED - scripts work from parent folder")
print("="*50)
