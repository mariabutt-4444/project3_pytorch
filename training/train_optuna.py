"""Tune the PyTorch MLP with Optuna and log all trials to MLflow."""

import copy
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
import torch.nn as nn
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from model import MLP, SteamDataset, set_seed

# Paths resolved relative to the project root so scripts work from any CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "train.npz"
VAL_SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "val.npz"
BEST_TRIAL_PATH = PROJECT_ROOT / "artifacts" / "best_trial.json"
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlruns"

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLFLOW_ARTIFACT_LOCATION = "./mlruns"
EXPERIMENT_NAME = "steam-popularity-pytorch"
REGISTRY_MODEL_NAME = "steam-popularity-mlp"
N_TRIALS = 30
MAX_EPOCHS = 100
PATIENCE = 10
SEED = 42


# Compute inverse-frequency class weights: total / (3 * class_count) from train labels.
def compute_class_weights(y_train):
    counts = np.bincount(y_train, minlength=3).astype(np.float32)
    total = float(len(y_train))
    weights = total / (3.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


# Log the trained PyTorch model in eval mode, handling MLflow 2.x vs 3.x APIs.
def log_pytorch_model(model, input_example):
    major_version = int(mlflow.__version__.split(".")[0])
    if major_version >= 3:
        return mlflow.pytorch.log_model(
            model,
            name="model",
            input_example=input_example,
        )
    return mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        input_example=input_example,
    )


# Evaluate the model on validation data using eval mode and no_grad.
def evaluate_validation(model, X_val_tensor, y_val_tensor, y_val_np, criterion):
    model.eval()
    with torch.no_grad():
        logits = model(X_val_tensor)
        val_loss = float(criterion(logits, y_val_tensor).item())
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    val_acc = float(accuracy_score(y_val_np, preds))
    val_macro_f1 = float(f1_score(y_val_np, preds, average="macro", zero_division=0))
    val_precision = float(precision_score(y_val_np, preds, average="macro", zero_division=0))
    val_recall = float(recall_score(y_val_np, preds, average="macro", zero_division=0))
    return val_loss, val_acc, val_macro_f1, val_precision, val_recall


# Train one MLP configuration with early stopping and log the full run to MLflow.
def train_one_trial(trial, X_train, y_train, X_val, y_val, class_weights):
    set_seed(SEED + trial.number)
    device = torch.device("cpu")

    # Sample hyperparameters from the small search space suited to 1,500 rows.
    params = {
        "n_layers": trial.suggest_categorical("n_layers", [2, 3]),
        "hidden_size": trial.suggest_categorical("hidden_size", [16, 32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
    }

    train_dataset = SteamDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], shuffle=True)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long, device=device)

    model = MLP(
        input_dim=X_train.shape[1],
        n_layers=params["n_layers"],
        hidden_size=params["hidden_size"],
        dropout=params["dropout"],
        num_classes=3,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])

    best_val_f1 = -1.0
    best_epoch = 0
    best_precision = 0.0
    best_recall = 0.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve_count = 0

    run_name = f"trial_{trial.number + 1:02d}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)

        for epoch in range(1, MAX_EPOCHS + 1):
            # Training pass
            model.train()
            running_loss = 0.0
            total_samples = 0
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                optimizer.zero_grad()
                logits = model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item()) * len(batch_y)
                total_samples += len(batch_y)

            train_loss = running_loss / total_samples

            # Validation pass
            val_loss, val_acc, val_macro_f1, val_prec, val_rec = evaluate_validation(
                model, X_val_tensor, y_val_tensor, y_val, criterion
            )

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_macro_f1,
                },
                step=epoch,
            )

            # Check for improvement in validation macro-F1 for early stopping.
            if val_macro_f1 > best_val_f1:
                best_val_f1 = val_macro_f1
                best_epoch = epoch
                best_precision = val_prec
                best_recall = val_rec
                best_state = copy.deepcopy(model.state_dict())
                no_improve_count = 0
            else:
                no_improve_count += 1
                if no_improve_count >= PATIENCE:
                    break

        # Reload best weights, set eval mode, log final metrics and model artifact.
        model.load_state_dict(best_state)
        model.eval()

        mlflow.log_metrics(
            {
                "best_val_macro_f1": best_val_f1,
                "best_epoch": best_epoch,
                "val_precision_macro": best_precision,
                "val_recall_macro": best_recall,
            }
        )

        input_example = X_val[:5].astype(np.float32)
        model_info = log_pytorch_model(model, input_example)

        trial.set_user_attr("run_id", run.info.run_id)
        trial.set_user_attr("model_uri", model_info.model_uri)

    return best_val_f1


# Run the 30-trial Optuna study, tag and register the best run, and save best_trial.json.
def main():
    set_seed(SEED)

    train_data = np.load(TRAIN_SPLIT_PATH)
    val_data = np.load(VAL_SPLIT_PATH)
    X_train, y_train = train_data["X"], train_data["y"]
    X_val, y_val = val_data["X"], val_data["y"]

    class_weights = compute_class_weights(y_train)
    print(f"Loaded train={X_train.shape}, val={X_val.shape}")
    print(f"Class weights (Low, Medium, High): {class_weights.tolist()}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    if client.get_experiment_by_name(EXPERIMENT_NAME) is None:
        # Use a relative artifact root so mlflow.db stays portable across machines.
        client.create_experiment(EXPERIMENT_NAME, artifact_location=MLFLOW_ARTIFACT_LOCATION)
    mlflow.set_experiment(EXPERIMENT_NAME)

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        lambda trial: train_one_trial(trial, X_train, y_train, X_val, y_val, class_weights),
        n_trials=N_TRIALS,
    )

    best_trial = study.best_trial
    best_run_id = best_trial.user_attrs["run_id"]
    best_model_uri = best_trial.user_attrs["model_uri"]

    # Tag the winning run and register its model in the MLflow Model Registry.
    client.set_tag(best_run_id, "best", "true")
    mlflow.register_model(best_model_uri, REGISTRY_MODEL_NAME)

    BEST_TRIAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": best_run_id,
        "model_uri": best_model_uri,
        "trial": best_trial.number,
        "best_params": best_trial.params,
        "best_val_macro_f1": float(best_trial.value),
    }
    with BEST_TRIAL_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Best trial: #{best_trial.number} (run_id={best_run_id})")
    print(f"Best val macro-F1: {best_trial.value:.4f}")
    print(f"Best params: {best_trial.params}")


if __name__ == "__main__":
    main()
