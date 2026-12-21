"""Data split integrity, preprocessing, and NumPy/PyTorch parity tests."""

import json
from pathlib import Path

import numpy as np
import pytest

from api.predict import PREPROCESS, WEIGHTS, forward_pass

ROOT = Path(__file__).resolve().parent.parent


def _batch_numpy_forward(X):
    n_layers = int(WEIGHTS["n_layers"])
    out = X.astype(np.float32)
    for idx in range(n_layers):
        out = out @ WEIGHTS[f"W{idx}"] + WEIGHTS[f"b{idx}"]
        if idx < n_layers - 1:
            out = np.maximum(0.0, out)
    shifted = out - np.max(out, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def test_splits_integrity_and_train_only_scaling():
    train = np.load(ROOT / "data/splits/train.npz")
    val = np.load(ROOT / "data/splits/val.npz")
    test = np.load(ROOT / "data/splits/test.npz")

    assert train["X"].shape == (1050, 22)
    assert val["X"].shape == (225, 22)
    assert test["X"].shape == (225, 22)

    for split in (train, val, test):
        assert split["X"].dtype == np.float32
        assert not np.isnan(split["X"]).any()
        assert not np.isinf(split["X"]).any()

    # Numeric columns (0..4) were standardized on train only
    assert np.allclose(train["X"][:, :5].mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(train["X"][:, :5].std(axis=0), 1.0, atol=1e-5)


def test_api_forward_matches_exported_metrics():
    test_data = np.load(ROOT / "data/splits/test.npz")
    metrics = json.loads((ROOT / "artifacts/metrics.json").read_text(encoding="utf-8"))
    expected = metrics["models"]["pytorch_mlp"]

    batch_probs = _batch_numpy_forward(test_data["X"])
    api_probs = np.array([forward_pass(test_data["X"][i : i + 1]) for i in range(len(test_data["X"]))])
    assert np.allclose(api_probs, batch_probs, atol=1e-6)

    preds = np.argmax(api_probs, axis=1)
    acc = float((preds == test_data["y"]).mean())
    assert abs(acc - expected["accuracy"]) < 1e-6


def test_pytorch_export_parity_when_local_mlruns_present():
    torch = pytest.importorskip("torch")
    best_trial = json.loads((ROOT / "artifacts/best_trial.json").read_text(encoding="utf-8"))
    model_id = best_trial["model_uri"].rstrip("/").split("/")[-1]
    pt_files = list((ROOT / "mlruns").glob(f"*/models/{model_id}/artifacts/data/*.pt2"))
    if not pt_files:
        pytest.skip("Local mlruns/*.pt2 export not present (gitignored in CI)")

    model = torch.export.load(str(pt_files[0])).module()
    val_X = np.load(ROOT / "data/splits/val.npz")["X"]
    with torch.no_grad():
        pt_probs = torch.softmax(model(torch.tensor(val_X, dtype=torch.float32)), dim=1).cpu().numpy()

    api_probs = np.array([forward_pass(val_X[i : i + 1]) for i in range(len(val_X))])
    assert np.allclose(api_probs, pt_probs, atol=1e-5)
    assert np.array_equal(np.argmax(api_probs, axis=1), np.argmax(pt_probs, axis=1))
    assert len(PREPROCESS["feature_order"]) == 22
