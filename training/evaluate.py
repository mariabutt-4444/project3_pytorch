"""Final test evaluation (run once), baseline comparison, CIs, ablation, weight export, and parity check."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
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
from sklearn.model_selection import StratifiedKFold, cross_val_score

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
    import mlflow
    import mlflow.pytorch
    import torch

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


# Compute bootstrap 95% confidence intervals for accuracy and macro-F1 on a fixed prediction vector.
def bootstrap_ci(y_true, y_pred, n_resamples=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = np.empty(n_resamples, dtype=np.float64)
    f1s = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        accs[i] = np.mean(yt == yp)
        f1s[i] = f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)
    return {
        "n_resamples": n_resamples,
        "accuracy_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "macro_f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
    }


# Run 5-fold stratified CV on train+val (never touching test) for classical baselines.
def compute_cv_summary(X_tv, y_tv, n_splits=5, seed=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = {
        "dummy_majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(class_weight="balanced", random_state=seed, max_iter=1000),
        "random_forest": RandomForestClassifier(class_weight="balanced", random_state=seed),
    }
    summary = {}
    for key, clf in models.items():
        scores = cross_val_score(clf, X_tv, y_tv, cv=cv, scoring="f1_macro")
        mean = float(scores.mean())
        std = float(scores.std(ddof=1))
        ci_half = 1.96 * std / np.sqrt(n_splits)
        summary[key] = {
            "n_splits": n_splits,
            "macro_f1_mean": mean,
            "macro_f1_std": std,
            "macro_f1_ci95": [max(0.0, mean - ci_half), min(1.0, mean + ci_half)],
        }
    return summary


# Measure release_year confounding via balanced Logistic Regression ablation.
def compute_release_year_ablation(X_train, y_train, X_val, y_val, X_test, y_test, year_col_idx=3):
    cols_no_year = [i for i in range(X_train.shape[1]) if i != year_col_idx]
    configs = {
        "only_release_year": [year_col_idx],
        "without_release_year": cols_no_year,
        "all_22_features": list(range(X_train.shape[1])),
    }
    results = {}
    for label, cols in configs.items():
        clf = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
        clf.fit(X_train[:, cols], y_train)
        val_pred = clf.predict(X_val[:, cols])
        test_pred = clf.predict(X_test[:, cols])
        results[label] = {
            "val_accuracy": float(accuracy_score(y_val, val_pred)),
            "val_macro_f1": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "test_macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        }
    return results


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
    import torch.nn as nn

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


# Evaluate the tuned MLP and baselines on the held-out test set, compute CIs/ablation, and verify parity.
def main():
    parser = argparse.ArgumentParser(description="Evaluate Steam popularity models on test split.")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Evaluate using existing artifacts/model_weights.npz without overwriting weights.",
    )
    args = parser.parse_args()

    train_data = np.load(TRAIN_SPLIT_PATH)
    val_data = np.load(VAL_SPLIT_PATH)
    test_data = np.load(TEST_SPLIT_PATH)

    X_train, y_train = train_data["X"], train_data["y"]
    X_val, y_val = val_data["X"], val_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]

    with BEST_TRIAL_PATH.open("r", encoding="utf-8") as f:
        best_trial = json.load(f)

    if args.metrics_only:
        exported_weights = np.load(WEIGHTS_PATH)
        mlp_probs_test = numpy_forward_proba(X_test, exported_weights)
        mlp_preds = np.argmax(mlp_probs_test, axis=1)
        mlp_val_preds = np.argmax(numpy_forward_proba(X_val, exported_weights), axis=1)
    else:
        import torch

        model = load_best_model(best_trial["model_uri"])
        try:
            model.eval()
        except NotImplementedError:
            # MLflow 3.x torch.export GraphModules are already exported in eval mode.
            pass
        with torch.no_grad():
            test_logits = model(torch.tensor(X_test, dtype=torch.float32))
            mlp_preds = torch.argmax(test_logits, dim=1).cpu().numpy()
            val_logits = model(torch.tensor(X_val, dtype=torch.float32))
            mlp_val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()

    mlp_metrics = compute_metrics(y_test, mlp_preds)
    mlp_metrics["bootstrap_95ci"] = bootstrap_ci(y_test, mlp_preds)
    mlp_val_acc = float(accuracy_score(y_val, mlp_val_preds))
    mlp_val_f1 = float(f1_score(y_val, mlp_val_preds, average="macro", zero_division=0))

    # Majority-class baseline (DummyClassifier)
    dummy_model = DummyClassifier(strategy="most_frequent")
    dummy_model.fit(X_train, y_train)
    dummy_preds = dummy_model.predict(X_test)
    dummy_metrics = compute_metrics(y_test, dummy_preds)
    dummy_metrics["bootstrap_95ci"] = bootstrap_ci(y_test, dummy_preds)

    # Train and evaluate Logistic Regression baseline on test.
    lr_model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_metrics = compute_metrics(y_test, lr_preds)
    lr_metrics["bootstrap_95ci"] = bootstrap_ci(y_test, lr_preds)

    # Train and evaluate Random Forest baseline on test.
    rf_model = RandomForestClassifier(class_weight="balanced", random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_metrics = compute_metrics(y_test, rf_preds)
    rf_metrics["bootstrap_95ci"] = bootstrap_ci(y_test, rf_preds)

    X_tv = np.vstack([X_train, X_val])
    y_tv = np.concatenate([y_train, y_val])
    cv_summary = compute_cv_summary(X_tv, y_tv)
    ablation = compute_release_year_ablation(X_train, y_train, X_val, y_val, X_test, y_test)

    class_counts_train = {
        name: int((y_train == idx).sum()) for idx, name in enumerate(CLASSES)
    }

    metrics_payload = {
        "classes": CLASSES,
        "split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "class_counts_train": class_counts_train,
        "best_params": best_trial["best_params"],
        "best_val_accuracy": mlp_val_acc,
        "best_val_macro_f1": mlp_val_f1,
        "best_run_id": best_trial["run_id"],
        "cv_5fold_train_val": cv_summary,
        "release_year_ablation": ablation,
        "models": {
            "pytorch_mlp": mlp_metrics,
            "logistic_regression": lr_metrics,
            "random_forest": rf_metrics,
            "dummy_majority": dummy_metrics,
        },
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    if not args.metrics_only:
        import torch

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
        print(f"NumPy vs PyTorch parity check PASSED (100 val rows, max abs diff={max_diff:.2e})")

    print("Test Evaluation Summary:")
    for model_key, m in metrics_payload["models"].items():
        ci = m["bootstrap_95ci"]["macro_f1_ci95"]
        print(
            f"  {model_key}: accuracy={m['accuracy']:.4f}, "
            f"macro_f1={m['macro_f1']:.4f} (95% CI [{ci[0]:.4f}, {ci[1]:.4f}])"
        )


if __name__ == "__main__":
    main()
