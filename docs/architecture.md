# DataPilot architecture

DataPilot is a modular monolith. The data and analysis domains own ingestion, profiling, and computation. FastAPI and Streamlit are adapters around those domains. Phase 1 established package boundaries, configuration, and process safety; Phase 2 added ingestion, profiling, and temporary session storage; Phase 3 adds a deterministic analysis engine that turns validated plans into bounded DuckDB queries.

## Modules

| Module | Responsibility | May import |
| --- | --- | --- |
| `datapilot.core` | Settings, application errors, structured logging, secret redaction | Pydantic and the standard library |
| `datapilot.api` | HTTP adapter, health/dataset/analysis routes, client-safe error responses | `datapilot.core`, `datapilot.data`, `datapilot.analysis`, `datapilot.schemas`, FastAPI |
| `datapilot.data` | Safe CSV/XLSX ingestion, column typing, Pandas profiling, isolated temporary dataset sessions | `datapilot.core`, Pandas, openpyxl |
| `datapilot.analysis` | Analysis plan schema, plan validation, restricted query compilation, bounded execution, structured results | `datapilot.core`, `datapilot.data`, Pandas, DuckDB |
| `datapilot.schemas` | Pydantic HTTP response shapes for dataset endpoints | Pydantic |
| `frontend` | Workspace UI adapter | `datapilot` metadata, Streamlit |
| Future `ai`, `visualization`, `reports` | Product capabilities added in later phases | `datapilot.core`, `datapilot.analysis` and their own libraries. They must not import Streamlit. |

The API and the UI must not become two places that calculate results. Profiling lives in `datapilot.data.profiling`; analysis lives in `datapilot.analysis`. Adapters call these modules or use the API.

`datapilot.analysis` must never import `datapilot.api`, `datapilot.schemas`, FastAPI, Streamlit, or an LLM client. The calculation path has no knowledge of HTTP or of any model provider; this is enforced by `tests/test_boundaries.py`.

## Runtime boundaries

- Python 3.12 is the only supported interpreter. Dependencies are exact pins in `pyproject.toml` and are installed into `.venv`.
- Pandas provides ingestion, profiling, and column typing. DuckDB executes analysis queries. Neither is reachable from `datapilot.core`.
- Settings come from the environment and an optional `.env` file. `OPENAI_API_KEY` is a `SecretStr`. Serialization reports only whether it is set. No code reads it yet.
- Logs are single-line JSON. The formatter redacts bearer tokens, `sk-` keys, and assignments to secret-like names.
- `DataPilotError` responses contain an error code and a message. They do not include tracebacks.
- Datasets are stored only under the configured temporary application directory, in unpredictable UUID session directories. Expiration cleanup removes only safe direct-child directories with DataPilot-managed contents; unknown files, links, and paths outside the canonical root are not traversed. Uploaded names never form storage paths. Invalid or incomplete managed session directories are cleaned up; invalid metadata is not exposed to clients.
- Upload limits are enforced both at the ASGI request-body level (file-size limit plus bounded multipart overhead) and while staging upload chunks. Dataset defaults are 100,000 rows, 200 columns, 2,000,000 total rectangular cells, and 10,000 characters per cell. XLSX defaults are 1,000 ZIP members, 100 MiB uncompressed total, and a 100:1 maximum per-member compression ratio. Session defaults are 50 active datasets and 500 MiB combined dataset payload.
- CSV accepts UTF-8 and UTF-8 with BOM, skips blank physical lines, rejects malformed row widths, preserves header text, and deterministically renames duplicate or blank headers (`Unnamed: n`, then `.1`, `.2`, etc. for collisions).
- `.xlsx` is supported through openpyxl in read-only, cached-value mode. Only the first worksheet is ingested. Formula cells are never recalculated; formulas without cached values are represented as missing. Macro-enabled workbooks and `.xls` are unsupported.
- Sessions expire after one hour by default and cleanup runs every five minutes. Initial cleanup failure aborts startup; periodic failures are logged and retried on the next interval. Session operations are protected by a process-local reentrant lock. The MVP supports exactly one Uvicorn worker; multiple worker processes are not safe because they do not share that lock.
- This public demo has no authentication or tenant-level authorization and is not intended for untrusted multi-tenant data. Deployments must also configure OS storage quotas and upstream request limits; application bounds alone are not a disk quota.
- Temporary datasets, secrets, virtual environments, and generated reports stay out of Git.

## Request body limit

`RequestBodyLimitMiddleware` runs for every HTTP request. It rejects a declared `Content-Length` above the budget before reading. Actual streamed bytes are counted only as the application consumes the ASGI request body, which covers chunked and understated bodies that a handler reads. Malformed and negative `Content-Length` values are not trusted and fall through to byte counting; duplicate headers are rejected if any value exceeds the budget. Trailing slashes are normalised so `/datasets/` cannot bypass the check. A chunked body that no handler reads is therefore not fully measured by this middleware.

Once a request is known to be oversized the middleware owns the response: it rewrites an application response start into a single `413` and completes the body exactly once. It never emits a second `http.response.start`. A response that has already started cannot have its status changed, so handlers must consume the request body before responding; the dataset upload route does. The middleware deliberately does not drain unread bodies; a reverse-proxy or web-server request-body limit should be configured in the deployment environment where available. This repository contains no such deployment configuration.

## Analysis pipeline

```
AnalysisPlan (Pydantic)
  → shape validation           plan.py        closed enums, arity, bounds
  → column allowlist           validation.py  exact name + kind match
  → restricted compilation     compiler.py    quoted identifiers, bound parameters
  → bounded execution          engine.py      fresh DuckDB, no external access
  → result validation          engine.py      output columns must match the plan
  → AnalysisResult             results.py     rows + evidence + execution metadata
```

### Why the plan is not a query language

The plan has no expression tree, no raw SQL field, no function name chosen by the caller, and no free-form predicate. Every field is a closed enum, a bounded list, or a column reference. A plan produced by a language model can therefore be validated without trusting it, which is the property Phase 3 needs before any AI layer is added.

### Compilation guarantees

- Identifiers are validated against the dataset allowlist and additionally double-quoted with embedded quotes doubled.
- All filter values are positional parameters. `in` and `not_in` expand to one placeholder per value; no value is ever interpolated.
- Function names, comparison operators, date granularities, sort directions, and the row limit come from allowlists in `compiler.py`.
- Operator/kind compatibility is a single explicit matrix in `validation.py`. Ordering operators are absent for boolean and text columns, so DuckDB never applies an implicit ordering the product has not defined.
- The statement is always a single `SELECT` or `WITH … SELECT`. `engine._is_safe_statement` rejects any `;` outside a quoted identifier and any head other than `SELECT`/`WITH`.
- Scalar aggregates carry no `LIMIT` because they return exactly one row. For `top_n`, explicit `sort` keys retain their priority and direction, and any missing group keys are appended ascending as tie-breakers; without an explicit sort, the first aggregate is ordered descending, followed by missing group keys ascending. For `group_by` without an explicit sort, group keys are ordered ascending. With an explicit `sort`, the requested keys are used as provided; a deterministic total order is guaranteed only when those keys uniquely determine the row order.

### NULL semantics

SQL three-valued logic is preserved and documented rather than hidden:

| Filter | NULL cell matches? |
| --- | --- |
| `in` | no |
| `not_in` | no — `NOT IN` over NULL evaluates to NULL, not TRUE |
| `ne` | yes — compiles to `IS DISTINCT FROM` |
| `contains` / `starts_with` | no |
| `is_null` / `is_not_null` | by definition |

### Execution guarantees

- A fresh in-memory DuckDB connection per analysis.
- `enable_external_access=false` blocks filesystem and network access; extension autoloading and unsigned extensions are disabled.
- `threads=1` and a bounded `memory_limit` limit one analysis to a predictable share of the process. `memory_limit` bounds DuckDB only; Pandas frames are process memory, which is why concurrency is capped separately.
- **Connection ownership:** the connection is created, used, and closed on the worker thread that runs the statements. The caller never closes it. On timeout the caller interrupts and waits a grace period; if the worker still has not returned, the connection stays owned by that worker and is released when it does. This removes the race where a caller closes a connection underneath a running query.
- **One deadline:** the budget covers the worker-backed work — the main statement and the matching-row count. Internal queries do not each receive a fresh timeout. The deadline is computed before `describe_columns`, validation, compilation and `prepare_frame`, so those steps consume the same budget. They run synchronously on the calling thread and cannot be interrupted by the watchdog. If preprocessing finishes after the deadline, the worker-backed query phase may never start and the request times out immediately. The timeout is therefore not a hard wall-clock bound on preprocessing. `duration_ms` still measures the whole operation, including preprocessing.
- The compiler fetches `limit + 1` rows so `truncated` is accurate rather than guessed.
- The matching-row count is skipped when there are no filters (every row matches) and reused from the primary statement for `count_rows`.
- Results are validated against the plan's expected output columns, and `AnalysisResult` re-checks row-count invariants and JSON safety before the response is built.
- **Slot ownership:** a concurrency slot is a lease. `execute` acquires it, then hands it to the analysis worker when the worker starts. The worker releases it in its own `finally`, after closing its connection. The caller never releases a slot it has handed off. If the caller times out while the worker is still alive, the slot stays occupied until that worker terminates, so live workers can never exceed `DATAPILOT_MAX_CONCURRENT_ANALYSES`. A slot is never freed merely because the request thread returned. Release is idempotent and lock-guarded, so a worker that finishes at the exact moment the caller gives up can neither leak nor double-release a permit. Paths with no worker — validation failure, frame-preparation failure, an already-expired deadline, a `Thread` construction failure, or a `Thread.start()` that raises an `Exception` — release the slot on the caller side. Construction runs entirely on the caller thread, so any failure there (including a `BaseException`) proves no worker exists and the slot is handed back. `Thread.start()` raises `Exception` only from code that runs before `_start_new_thread` creates the thread, so an `Exception` there likewise proves no worker exists. An asynchronous `BaseException` (`KeyboardInterrupt`, `SystemExit`) can be delivered while `start()` is blocked in `Event.wait()` *after* the thread was created; in that case the slot is left to the worker rather than released, because freeing it under a live worker is the worse failure. Excess requests receive `503 analysis_capacity_reached` instead of queueing.

### Data normalization

- Non-finite numeric values in uploaded data are converted to null before analysis, so `SUM` cannot return `infinity` that would then serialize as `null`.
- Non-finite values are rejected as filter inputs, so the caller cannot ask for a comparison with `NaN`.
- Integer filter values are limited to `|value| <= 2**53`. DuckDB binds larger Python ints losslessly as HUGEINT, but a DOUBLE column converts the bound integer to binary64 for the comparison; `2**53 + 1` already compares equal to a DOUBLE holding `2**53`. Since all numeric columns share one `numeric` kind, validation applies the strictest safe boundary uniformly. The `Filter` model enforces the boundary for scalars, `in`/`not_in` items and both `between` values, so oversized integers are rejected during Pydantic request validation (HTTP 422). Dataset-aware validation repeats the check and raises `InvalidAnalysisPlanError` if a plan bypassed the model. Values are never coerced to float or truncated.
- `json_safe_value` converts anything that is not a JSON scalar to text, so an unexpected cell type cannot escape through a response.

## Process model

Run Uvicorn and Streamlit as separate local processes. They do not share state. Uploaded datasets live temporarily in the API process session store. Streamlit will send files and questions to the API and render the API's computed results.

When an AI layer is added, it will receive a schema and locally computed profile statistics, then return a validated plan. It will not receive raw datasets, and its output will not be executed as Python or unrestricted SQL. The analysis engine already accepts only validated plans, so the AI layer cannot widen the query surface.
