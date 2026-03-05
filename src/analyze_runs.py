import wandb
import pandas as pd
import os

api = wandb.Api()
entity = "me22b196-indian-institute-of-technology-madras"
project = "da6401_assignment1"

runs = api.runs(f"{entity}/{project}")

print(f"Found {len(runs)} runs.")

data = []
for run in runs:
    row = {
        "name": run.name,
        "state": run.state,
        "experiment": run.config.get("experiment", "unknown"),
        "dataset": run.config.get("dataset", "mnist"),
    }
    
    # Get all metrics
    for k, v in run.summary._json_dict.items():
        if isinstance(v, (int, float)):
            row[k] = v
            
    # Get all configs
    for k, v in run.config.items():
        if isinstance(v, (int, float, str)):
            row[f"cfg_{k}"] = v
            
    data.append(row)

df = pd.DataFrame(data)

# Sort by test accuracy if available
if "test_accuracy" in df.columns:
    df = df.sort_values(by="test_accuracy", ascending=False)
    
print("\nTop 5 Runs by Test Accuracy:")
if "test_accuracy" in df.columns:
    cols_to_show = ["name", "experiment", "test_accuracy", "cfg_optimizer", "cfg_activation", "cfg_num_layers", "cfg_lr"]
    existing_cols = [c for c in cols_to_show if c in df.columns]
    print(df[existing_cols].head(5).to_string(index=False))
else:
    print("No test accuracy data yet.")
    
print("\nOptimizer Comparison (Exp 2.3):")
opt_df = df[df["experiment"] == "2.3"]
if not opt_df.empty and "test_accuracy" in opt_df.columns:
    print(opt_df[["name", "cfg_optimizer", "test_accuracy"]].sort_values("test_accuracy", ascending=False).to_string(index=False))

print("\nLoss Comparison (Exp 2.6):")
loss_df = df[df["experiment"] == "2.6"]
if not loss_df.empty and "test_accuracy" in loss_df.columns:
    print(loss_df[["name", "cfg_loss", "test_accuracy"]].sort_values("test_accuracy", ascending=False).to_string(index=False))
    
print("\nFashion-MNIST Transfer (Exp 2.10):")
fmnist_df = df[df["experiment"] == "2.10"]
if not fmnist_df.empty and "test_accuracy" in fmnist_df.columns:
    print(fmnist_df[["name", "test_accuracy", "test_f1", "cfg_optimizer"]].sort_values("test_accuracy", ascending=False).to_string(index=False))
