# Changelog

All notable changes to `project3_pytorch`, summarized from `git log`.

## 2026-12-27

### Documentation & Tooling
- Updated `README.md` project structure to include `api/health.py`, `tests/`, and `.github/workflows/ci.yml`, and corrected `artifacts/metrics.json` description to cover all 4 models (including the Dummy baseline), CV, CIs, and ablation (`7febe0b`).
- Added local `pytest` testing instructions and GitHub Actions CI overview to `README.md` (`b20b919`).
- Documented `/api/health`, `/api/options`, `/api/metrics`, and `/api/predict` (including local serving status and an example request) in `README.md` (`7d6f8de`).
- Added `docs/TROUBLESHOOTING.md` covering virtual environment activation, port 8000 conflicts, and running MLflow UI from the project root (`7c90457`).
- Added `.editorconfig` specifying UTF-8, final newline, 4-space indentation for Python, and 2-space indentation for JSON, YAML, HTML, CSS, and JS (`5bd1eea`).

## 2026-12-21

### ML, Evaluation & UI (`f1559b1`)
- Added `dummy_majority` baseline, 5-fold cross-validation (`cv_5fold_train_val`), bootstrap 95% confidence intervals, `release_year` ablation, and limitations UI.
- Updated `training/evaluate.py`, `artifacts/metrics.json`, `public/fallback-metrics.json`, `public/index.html`, `public/script.js`, and `public/style.css`.

### API, Testing & CI (`fa7a795`)
- Added `GET /api/health` (`api/health.py`) checking loaded artifacts and weight shapes.
- Hardened `/api/predict` validation and body size/header handling (`api/predict.py`, `local_server.py`) and added `"Other"` genre option (`api/options.py`, `public/fallback-options.json`).
- Added `pytest` suite (`tests/test_api.py`, `tests/test_data_and_parity.py`) and GitHub Actions workflow (`.github/workflows/ci.yml`).
- Updated `requirements.txt` and `vercel.json`.

### Repository Cleanup (`cc30192`)
- Updated `.gitignore` and `README.md` to ignore/untrack `mlflow.db`, `mlruns/`, and stale frontend backup folders (`backup_public/`, `frontend-backup-20261205-160513/`, `frontend-backup-tabs-20261205-162441/`).
- Switched to portable relative MLflow paths.

### UI Fixes (`cbb809a`)
- Resolved mobile drawer stacking, gallery 404s, responsive layout, and currency display issues.
- Replaced `public/bg-gaming.jpg` with `public/bg-gaming.webp`.
- Updated `public/index.html`, `public/script.js`, and `public/style.css`.

## 2026-12-05

### Initial Release (`df1a792`)
- Initial commit of the Steam Game Popularity Predictor: `training/` pipeline (`prepare_data.py`, `model.py`, `train_optuna.py`, `evaluate.py`), NumPy-only Vercel endpoints (`api/predict.py`, `api/metrics.py`, `api/options.py`), `local_server.py`, `artifacts/`, `public/` frontend, and `vercel.json`.
