# DataPilot

Turn business data into clear decisions.

DataPilot is a professional workspace for business users, managers, and analysts. This repository contains the Phase 1 foundation: application settings, safe logging, a FastAPI health check, a Streamlit entry point, and tests. Dataset upload, analysis, AI features, and deployment are not included yet.

The supported runtime is Python 3.12. Install and run everything from the project virtual environment.

## Setup (Windows PowerShell)

From `C:\Users\Reza\Projects\DataPilot`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Optional shell activation:

```powershell
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by execution policy, keep calling `.\.venv\Scripts\python.exe` directly. Do not install these packages into the global Python environment.

Copy `.env.example` to `.env` only when you need local overrides. Leave `OPENAI_API_KEY` empty until a later phase needs it. Do not commit `.env`.

## Run

API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn datapilot.api.app:app --host 127.0.0.1 --port 8000
```

Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Layout

`src/datapilot/core` holds settings, errors, and logging. `src/datapilot/api` is the FastAPI adapter. `frontend/streamlit_app.py` is the Streamlit adapter. See [docs/architecture.md](docs/architecture.md) for the dependency boundaries.
