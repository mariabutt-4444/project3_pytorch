# Steam Game Popularity Predictor (Project 3)

Predicts a Steam game's popularity tier (**Low / Hidden gem**, **Medium / Rising**, or **High / Viral**) using **pre-launch features only**.  
Built with a **PyTorch MLP**, tuned with **Optuna**, tracked in **MLflow**, and served via **NumPy-only Vercel serverless functions** with a vanilla HTML/CSS/JS frontend.

---

## Project Structure

```text
project3_pytorch/
  data/
    steam.csv                  # Raw dataset (27,075 games)
    cleaned_games.csv          # Stratified 1,500-row sample
    rejected_rows.csv          # Invalid rows with rejection reasons
    splits/                    # train.npz (1050), val.npz (225), test.npz (225)
  training/
    prepare_data.py            # Validation, 1,500-row sampling, 70/15/15 split, train-only preprocessing
    model.py                   # set_seed(), SteamDataset, MLP
    train_optuna.py            # 30-trial Optuna tuning + MLflow tracking (train & val only)
    evaluate.py                # Single test evaluation, LR/RF baselines, weight export, parity check
  artifacts/
    preprocess.json            # Feature order, train means/stds, top-12 genres, year range, valid ages
    best_trial.json            # Winning Optuna trial metadata and MLflow URI
    metrics.json               # Test metrics and confusion matrices for all 4 models (incl. Dummy baseline), CV, CIs, and ablation
    model_weights.npz          # Pure NumPy weights/biases exported from the winning PyTorch MLP
  api/
    health.py                  # GET /api/health (artifact readiness and shape check)
    predict.py                 # POST /api/predict (NumPy-only forward pass + strict validation)
    metrics.py                 # GET /api/metrics
    options.py                 # GET /api/options
  tests/
    test_api.py                # API endpoint, validation, and body-limit tests
    test_data_and_parity.py    # Split integrity, train-only scaling, and parity tests
  .github/
    workflows/
      ci.yml                   # GitHub Actions CI (py_compile, JS syntax, pytest)
  public/
    index.html                 # Deep Space Nebula frontend
    style.css                  # Responsive frosted-glass styling & CSS stars
    script.js                  # Vanilla JS form handling, animated ring, Model Lab
    mlflow/                    # Optional MLflow UI screenshots
  local_server.py              # Standard-library http.server for local testing
  requirements.txt             # Vercel runtime dependencies (numpy only)
  requirements-train.txt       # Pinned local training dependencies
  vercel.json                  # Includes artifacts/** in api/*.py functions
  .vercelignore                # Excludes data/, training/, mlruns/, mlflow.db, .venv/, __pycache__/
  .gitignore                   # Ignores .env, .venv/, __pycache__/, mlruns/, mlflow.db*, stale backups
```

---

## Setup (Python 3.11 or 3.12, CPU-Only)

Create and activate a virtual environment inside `project3_pytorch/`, then install the pinned training dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-train.txt
```

> **Note:** On macOS/Linux, activate with `source .venv/bin/activate` and use `python3`.

---

## Exact Run Order (Reproducing Training From Scratch)

Run all commands from the `project3_pytorch/` root directory. Because `mlflow.db` and `mlruns/` are intentionally gitignored (they store local SQLite tracking state and model binaries), start clean when reproducing on a new machine:

```powershell
# 1. Remove any stale local MLflow database/artifacts from a previous machine or MLflow version
Remove-Item -Recurse -Force mlruns, mlflow.db, mlflow.db-shm, mlflow.db-wal -ErrorAction SilentlyContinue

# 2. Prepare deterministic splits and train-only preprocessor (seed=42)
python training/prepare_data.py

# 3. Run 30 Optuna trials and log to relative sqlite:///mlflow.db + ./mlruns
python training/train_optuna.py

# 4. Evaluate once on test.npz, export artifacts/model_weights.npz, and check PyTorch-vs-NumPy parity
python training/evaluate.py

# 5. Serve the dashboard and /api/* locally
python local_server.py
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

> **Portability note:** `train_optuna.py` uses relative MLflow URIs (`sqlite:///mlflow.db` and `./mlruns`) so tracking state stays local to your machine. Pre-exported `artifacts/` are committed so the web app and API run immediately without retraining or needing MLflow installed.

---

## Opening the MLflow UI

To inspect all 30 Optuna trial runs, per-epoch learning curves, tags, and the registered model:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). You can optionally save screenshots into `public/mlflow/` (`mlflow_experiments.png`, `mlflow_run_metrics.png`, `mlflow_registry.png`) to display them in the UI gallery.

---

## Testing & CI

Run the test suite locally from the `project3_pytorch/` root directory (only `numpy` and `pytest` are required for the core suite):

```powershell
python -m pip install -r requirements.txt pytest
python -m pytest -v
```

> **Note:** On Windows, if your `.venv` is activated, `pytest -v` also works directly. `test_pytorch_export_parity_when_local_mlruns_present` is automatically skipped when `torch` or the gitignored `mlruns/*.pt2` export is absent.

GitHub Actions (`.github/workflows/ci.yml`) runs on every `push` and `pull_request` to `main` using Python 3.12 and Node.js 20, and checks:

1. **Dependency install**: `pip install -r requirements.txt pytest`
2. **Python syntax**: `python -m py_compile local_server.py api/*.py training/*.py tests/*.py`
3. **Frontend JS syntax**: `node --check public/script.js`
4. **Tests**: `pytest -v` (`tests/test_api.py` and `tests/test_data_and_parity.py`)

---

## API Endpoints

All four endpoints are served both on Vercel (`api/*.py`) and locally via `local_server.py`:

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Verifies loaded artifacts and weight matrix shapes (`200 ok`, or `503 error`). |
| `GET` | `/api/options` | Returns allowed `genres` (top-12 from train + `"Other"`), `year_min`/`year_max` (`2005`–`2019`), and `valid_ages` (`[0, 3, 7, 12, 16, 18]`). |
| `GET` | `/api/metrics` | Returns `artifacts/metrics.json` (4 models including `dummy_majority`, 5-fold CV, bootstrap 95% CIs, and `release_year` ablation). |
| `POST` | `/api/predict` | Runs strict JSON validation and NumPy-only MLP inference; returns `tier`, `tier_index`, `confidence`, and `probabilities`. |

Validation rules on `POST /api/predict`: exact allowed fields only (no unknown/missing keys), `price` finite number `0–500`, `achievements` integer `0–10000`, `required_age` in `valid_ages`, `release_year` integer `year_min–year_max`, `release_month` integer `1–12`, booleans for platform/mode flags (at least one platform `true`), non-empty deduplicated `genres` list from allowed options (`"Other"` supported), booleans rejected as numbers, invalid/negative `Content-Length` returns `400`, and payloads over `16 KB` return `413`.

Example request:

```powershell
curl.exe -X POST http://localhost:8000/api/predict `
  -H "Content-Type: application/json" `
  -d '{"price":9.99,"achievements":20,"required_age":0,"release_year":2019,"release_month":6,"genres":["Indie","Action"],"windows":true,"mac":false,"linux":false,"single_player":true,"multi_player":false}'
```

---

## Deploying to Vercel

1. Commit `artifacts/` (`preprocess.json`, `model_weights.npz`, `metrics.json`, `best_trial.json`) to Git so Vercel can bundle them into `api/*.py` via `vercel.json`.
2. Connect the repository in Vercel:
   - If `project3_pytorch` is the **Git repository root**, leave Vercel's **Root Directory** empty.
   - If `project3_pytorch` is a **subfolder** inside a larger repository, set Vercel's **Root Directory** to `project3_pytorch`.
3. Vercel reads `requirements.txt` (`numpy` only), `vercel.json`, and `.vercelignore`, keeping the serverless bundle well under the 250 MB limit.

---

## Simplest Choices & Notes

- **Deterministic preprocessing & sampling**: Uses `random_state=42` and `set_seed(42)` across splits, sampling, and baselines.
- **Baselines**: `LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)` and `RandomForestClassifier(class_weight="balanced", random_state=42)` are trained without tuning on the same 1,050-row training split.
- **Weight export format**: `artifacts/model_weights.npz` stores `n_layers` as the total number of `Linear` layers (`hidden + output`) alongside `W0..W{n-1}` (transposed to `in x out`) and `b0..b{n-1}`.
- **MLflow 3.x model loading**: In MLflow 3.x + PyTorch 2.15, `mlflow.pytorch.load_model()` returns a `torch.export` `GraphModule` already in inference mode whose `.eval()` raises `NotImplementedError`; `evaluate.py` handles this cleanly and extracts weights from `state_dict()`.

---

## Viva Cheat Sheet

### Files (Plain-English Summary)

- **`training/prepare_data.py`**: Reads `data/steam.csv`, removes duplicate `appid`s, validates every row (sending bad rows to `data/rejected_rows.csv`), takes a stratified 1,500-row sample (`data/cleaned_games.csv`), splits 70/15/15 first, fits numeric scaling + top-12 genres on `train` only, and saves `train.npz`, `val.npz`, `test.npz`, and `artifacts/preprocess.json`.
- **`training/model.py`**: Defines `set_seed()` for reproducibility, `SteamDataset` to wrap NumPy arrays as PyTorch tensors, and `MLP` (`Linear -> ReLU -> Dropout` repeated `n_layers` times, ending with a 3-class `Linear` output).
- **`training/train_optuna.py`**: Loads only `train.npz` and `val.npz` (never `test.npz`), computes inverse-frequency class weights from train labels, runs 30 Optuna TPE trials with early stopping (patience 10), logs every trial and model to `sqlite:///mlflow.db`, tags `best=true`, registers `steam-popularity-mlp`, and writes `artifacts/best_trial.json`.
- **`training/evaluate.py`**: The only script that touches `test.npz`, and only once. Evaluates the winning PyTorch MLP plus Logistic Regression and Random Forest baselines, writes `artifacts/metrics.json`, exports `artifacts/model_weights.npz`, and verifies NumPy-vs-PyTorch probability parity on 100 validation rows.
- **`api/predict.py`**: Vercel `POST /api/predict` handler that strictly validates JSON types/ranges (rejecting booleans passed as numbers), transforms the 22 features in exact order, runs the MLP forward pass using only NumPy, and returns class probabilities.
- **`api/metrics.py`**: Vercel `GET /api/metrics` handler returning `artifacts/metrics.json`.
- **`api/options.py`**: Vercel `GET /api/options` handler returning allowed genres, release year bounds, and valid ages from `artifacts/preprocess.json`.
- **`local_server.py`**: Standard-library HTTP server serving `public/` and routing `/api/*` locally on port 8000 without needing `__init__.py` in `api/`.
- **`public/index.html`, `style.css`, `script.js`**: Plain HTML/CSS/vanilla JS Deep Space Nebula interface with animated confidence ring, probability bars, model comparison table, 3x3 confusion matrix heatmap, and MLflow screenshot placeholders.

### Core Concepts (For Viva Questions)

- **Why only 1,500 rows, and why are test metrics noisy?**  
  Course requirement limits the dataset to exactly 1,500 rows so training stays fast on CPU. A 15% test split has only 225 games (with just ~39 Medium and ~31 High examples), so changing predictions on just a few games noticeably shifts macro-F1.
- **Why fit the scaler and top-12 genres on `train` only?**  
  Computing means, standard deviations, or genre frequencies on validation/test rows leaks future information into training ("data leakage") and gives overly optimistic scores.
- **Why use `model.eval()` and `torch.no_grad()`?**  
  `model.eval()` turns off Dropout randomness so predictions are deterministic at inference, and `torch.no_grad()` skips gradient tracking to save memory and speed up evaluation.
- **Why are tiers imbalanced, and why use macro-F1 + class weights?**  
  On Steam, most indie/small games sell under 20,000 copies (~68.7% Low, ~17.6% Medium, ~13.7% High). Plain accuracy can look high by guessing "Low" for everything. Inverse-frequency class weights penalize minority-class mistakes during training, and macro-F1 weights all three tiers equally when scoring.
- **What does Optuna do?**  
  Instead of blind grid search, Optuna's Tree-structured Parzen Estimator (TPE) sampler chooses promising hyperparameter combinations (`n_layers`, `hidden_size`, `dropout`, `lr`, `batch_size`) based on past trial validation macro-F1 scores.
- **What does MLflow log?**  
  MLflow records each trial's hyperparameters, per-epoch `train_loss`, `val_loss`, `val_accuracy`, and `val_macro_f1`, final summary metrics, the serialized PyTorch model artifact, a `best=true` tag, and the registered model version in `sqlite:///mlflow.db`.
- **Why NumPy inference on Vercel?**  
  Vercel Python serverless functions have a 250 MB deployment size limit, which PyTorch exceeds. Exporting trained `Linear` weights to `model_weights.npz` lets the API compute the exact same `x @ W + b`, ReLU, and softmax math using only NumPy (`< 100 KB` of weights).
