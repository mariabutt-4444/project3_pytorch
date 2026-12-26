# Troubleshooting Guide

Common setup and runtime issues for `project3_pytorch`.

## 1. Virtual Environment Activation

If `python`, `pytest`, or `mlflow` cannot be found, or the wrong Python version is active:

**Windows (PowerShell):**

```powershell
# Confirm you are inside the project3_pytorch/ folder
Get-Location

# Create the venv if it does not exist yet (Python 3.11 or 3.12 for training deps)
py -3.12 -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution with an execution policy error, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

Once activated, confirm the interpreter points to `.venv` and install dependencies:

- For serving/testing only: `pip install -r requirements.txt pytest`
- For training/MLflow: `pip install -r requirements-train.txt`

If `pytest` is not on your `PATH`, run `python -m pytest -v`.

---

## 2. Port 8000 Already in Use

`local_server.py` binds to `127.0.0.1:8000`. If another process (or a previous `local_server.py` run) is still holding port `8000`, you will see an error like `OSError: [WinError 10048]`.

**Windows (PowerShell):**

```powershell
# Find the process ID (PID) listening on port 8000
Get-NetTCPConnection -LocalPort 8000 -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess

# Check which program owns that PID (replace <PID>)
Get-Process -Id <PID>

# Stop the process if it is a stale local_server.py instance
Stop-Process -Id <PID>
```

**macOS / Linux:**

```bash
lsof -i :8000
kill <PID>
```

Then start the server again from the project root:

```powershell
python local_server.py
```

---

## 3. MLflow UI Not Showing Runs

`training/train_optuna.py` uses relative tracking paths (`sqlite:///mlflow.db` and `./mlruns`). If you start `mlflow ui` from a parent folder or another directory, MLflow creates/opens an empty database there and shows no runs.

1. Change into the `project3_pytorch/` root directory first (the folder containing `mlflow.db` and `mlruns/`):

   ```powershell
   cd path\to\project3_pytorch
   Test-Path .\mlflow.db
   ```

2. Launch the UI with the explicit SQLite URI:

   ```powershell
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

3. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) and select the `steam-popularity-pytorch` experiment.

> **Note:** `mlflow.db` and `mlruns/` are gitignored, so a fresh clone will not contain local MLflow runs until you run `training/train_optuna.py`. The web app and API do not require MLflow to run because they serve the committed `artifacts/` files.
