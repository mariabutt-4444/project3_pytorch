"""Final test evaluation (run once), baseline comparison, weight export, and parity check."""

import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

# Paths resolved relative to the project root so scripts work from any CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "train.npz"
VAL_SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "val.npz"
TEST_SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "test.npz"
PREPROCESS_PATH = PROJECT_ROOT / "artifacts" / "preprocess.json"
BEST_TRIAL_PATH = PROJECT_ROOT / "artifacts" / "best_trial.json"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"
WEIGHTS_PATH = PROJECT_ROOT / "artifacts" / "model_weights.npz"
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlruns"

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
CLASSES = ["Low", "Medium", "High"]


# Load the winning PyTorch model from MLflow, falling back to local mlruns/ artifacts if relocated.
def load_best_model(model_uri):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        return mlflow.pytorch.load_model(model_uri)
    except Exception as exc:
        model_id = model_uri.rstrip("/").split("/")[-1]
        candidates = list(MLFLOW_ARTIFACTS_DIR.glob(f"*/models/{model_id}/artifacts/data/*.pt2"))
        if not candidates:
            raise RuntimeError(
                f"Could not load model '{model_uri}' from MLflow ({exc}) "
                f"and no local .pt2 fallback was found under {MLFLOW_ARTIFACTS_DIR}."
            ) from exc
        print(f"MLflow load failed ({type(exc).__name__}); loading local export: {candidates[0]}")
        return torch.export.load(str(candidates[0])).module()


# Compute accuracy, macro metrics, per-class metrics, and 3x3 confusion matrix.
def compute_metrics(y_true, y_pred):
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    per_class = {}
    for idx, name in enumerate(CLASSES):
        per_class[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


# Export Linear layer weights (transposed to in x out) and biases to a .npz file.
def export_numpy_weights(model, output_path):
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if linear_layers:
        arrays = {"n_layers": np.array(len(linear_layers), dtype=np.int64)}
        for idx, layer in enumerate(linear_layers):
            arrays[f"W{idx}"] = layer.weight.detach().cpu().numpy().T.astype(np.float32)
            arrays[f"b{idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    else:
        # MLflow 3.x loads torch.export GraphModules whose Linear weights are in state_dict.
        state = model.state_dict()
        weight_keys = [k for k in state.keys() if k.endswith(".weight")]
        arrays = {"n_layers": np.array(len(weight_keys), dtype=np.int64)}
        for idx, w_key in enumerate(weight_keys):
            b_key = w_key[: -len(".weight")] + ".bias"
            arrays[f"W{idx}"] = state[w_key].detach().cpu().numpy().T.astype(np.float32)
            arrays[f"b{idx}"] = state[b_key].detach().cpu().numpy().astype(np.float32)
    np.savez(output_path, **arrays)


# Run the exact MLP forward pass using only NumPy (ReLU on hidden layers + softmax).
def numpy_forward_proba(X, weights):
    n_layers = int(weights["n_layers"])
    out = X.astype(np.float32)
    for idx in range(n_layers):
        out = out @ weights[f"W{idx}"] + weights[f"b{idx}"]
        if idx < n_layers - 1:
            out = np.maximum(0.0, out)

    # Subtract row max before exp for numerical stability.
    shifted = out - np.max(out, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


# Evaluate the tuned MLP and two baselines on the held-out test set, then verify parity.
def main():
    train_data = np.load(TRAIN_SPLIT_PATH)
    val_data = np.load(VAL_SPLIT_PATH)
    test_data = np.load(TEST_SPLIT_PATH)

    X_train, y_train = train_data["X"], train_data["y"]
    X_val = val_data["X"]
    X_test, y_test = test_data["X"], test_data["y"]

    with BEST_TRIAL_PATH.open("r", encoding="utf-8") as f:
        best_trial = json.load(f)

    # Load best PyTorch model from MLflow (or local relative mlruns/ fallback) and evaluate on test once.
    model = load_best_model(best_trial["model_uri"])
    try:
        model.eval()
    except NotImplementedError:
        # MLflow 3.x torch.export GraphModules are already exported in eval mode.
        pass
    with torch.no_grad():
        test_logits = model(torch.tensor(X_test, dtype=torch.float32))
        mlp_preds = torch.argmax(test_logits, dim=1).cpu().numpy()

    mlp_metrics = compute_metrics(y_test, mlp_preds)

    # Train and evaluate Logistic Regression baseline on test.
    lr_model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_metrics = compute_metrics(y_test, lr_preds)

    # Train and evaluate Random Forest baseline on test.
    rf_model = RandomForestClassifier(class_weight="balanced", random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_metrics = compute_metrics(y_test, rf_preds)

    class_counts_train = {
        name: int((y_train == idx).sum()) for idx, name in enumerate(CLASSES)
    }

    metrics_payload = {
        "classes": CLASSES,
        "split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(val_data["y"])),
            "test": int(len(y_test)),
        },
        "class_counts_train": class_counts_train,
        "best_params": best_trial["best_params"],
        "best_val_macro_f1": best_trial["best_val_macro_f1"],
        "best_run_id": best_trial["run_id"],
        "models": {
            "pytorch_mlp": mlp_metrics,
            "logistic_regression": lr_metrics,
            "random_forest": rf_metrics,
        },
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Export NumPy weights and check parity against PyTorch on 100 validation rows.
    export_numpy_weights(model, WEIGHTS_PATH)
    exported_weights = np.load(WEIGHTS_PATH)

    val_sample = X_val[:100]
    with torch.no_grad():
        pt_logits = model(torch.tensor(val_sample, dtype=torch.float32))
        pt_probs = torch.softmax(pt_logits, dim=1).cpu().numpy()

    np_probs = numpy_forward_proba(val_sample, exported_weights)
    max_diff = float(np.max(np.abs(np_probs - pt_probs)))
    assert np.allclose(np_probs, pt_probs, atol=1e-5), f"Parity check failed: max_diff={max_diff}"

    print("Test Evaluation Summary:")
    for model_key, m in metrics_payload["models"].items():
        print(
            f"  {model_key}: accuracy={m['accuracy']:.4f}, "
            f"macro_f1={m['macro_f1']:.4f}, "
            f"macro_prec={m['macro_precision']:.4f}, "
            f"macro_rec={m['macro_recall']:.4f}"
        )
    print(f"NumPy vs PyTorch parity check PASSED (100 val rows, max abs diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
