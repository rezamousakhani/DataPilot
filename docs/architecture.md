# DataPilot architecture

DataPilot is a modular monolith. One domain will own data and calculations. FastAPI and Streamlit are adapters around that domain. Phase 1 establishes the package boundaries, configuration, and process safety. It does not implement ingestion, analysis, or model calls.

## Modules

| Module | Responsibility | May import |
| --- | --- | --- |
| `datapilot.core` | Settings, application errors, structured logging, secret redaction | Pydantic and the standard library |
| `datapilot.api` | HTTP adapter, health route, client-safe error responses | `datapilot.core`, FastAPI |
| `frontend` | Workspace UI adapter | `datapilot` metadata, Streamlit |
| Future `sessions`, `ingestion`, `profiling`, `analysis`, `ai`, `visualization`, `reports` | Product capabilities added in later phases | `datapilot.core` and their own libraries. They must not import Streamlit. |

The API and the UI must not become two places that calculate results. Later phases will put numerical work in an analysis module. Both adapters will call that module, or the UI will call the API.

## Runtime boundaries

- Python 3.12 is the only supported interpreter. Dependencies are exact pins in `pyproject.toml` and are installed into `.venv`.
- DuckDB is the approved analytical engine. Pandas is pinned because Streamlit requires it and later profiling will use it. Neither library is called by foundation code.
- Settings come from the environment and an optional `.env` file. `OPENAI_API_KEY` is a `SecretStr`. Serialization reports only whether it is set.
- Logs are single-line JSON. The formatter redacts bearer tokens, `sk-` keys, and assignments to secret-like names.
- `DataPilotError` responses contain an error code and a message. They do not include tracebacks.
- Temporary datasets, secrets, virtual environments, and generated reports stay out of Git.

## Process model

For this phase, run Uvicorn and Streamlit as separate local processes. They do not share state. Later, uploaded data will live in an API session store. Streamlit will send files and questions to the API and render the API's computed results.

The model, when added, will receive a schema and locally computed profile statistics, then return a validated plan. It will not receive raw datasets, and its output will not be executed as Python or unrestricted SQL.
