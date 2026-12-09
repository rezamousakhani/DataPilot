# DataPilot

Turn business data into clear decisions.

DataPilot is a professional workspace for business users, managers, and analysts. This repository contains the Phase 1 foundation, the Phase 2 data engine, and the Phase 3 deterministic analysis engine: application settings, safe logging, FastAPI health/dataset/analysis endpoints, temporary dataset sessions, Pandas-based profiling, a restricted DuckDB query engine, a Streamlit entry point, and tests. There is no AI integration yet; every number the platform reports is computed by Pandas or DuckDB.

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

The Streamlit app is currently a placeholder; it does not call the API yet.

## Datasets

Uploads are available at `POST /datasets` for `.csv` and `.xlsx` only. CSV accepts UTF-8 and UTF-8 with BOM; malformed rows and invalid encodings are rejected. XLSX ingestion reads only the first worksheet using cached values. Formulas are never evaluated; a formula without a cached result is read as missing. Macro-enabled files and `.xls` are unsupported. An empty upload is a client error (`400 invalid_dataset`), not a server error.

Uploads are staged in random, temporary session directories and are never retained permanently. A session expires after one hour by default; cleanup runs every five minutes and removes expired, incomplete, and malformed managed sessions. Startup fails closed if initial cleanup cannot run. Run exactly one Uvicorn worker: the session store uses process-local locking and does not coordinate multiple workers.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/datasets` | Upload a `.csv` or `.xlsx` file, returns `dataset_id` and metadata |
| `GET` | `/datasets/{dataset_id}` | Session metadata |
| `GET` | `/datasets/{dataset_id}/preview?limit=20` | First rows (`limit` 1–100) |
| `GET` | `/datasets/{dataset_id}/profile` | Column statistics, duplicates, correlations |
| `GET` | `/datasets/{dataset_id}/schema` | Column names with analysis kinds (`numeric`, `datetime`, `boolean`, `string`) |
| `POST` | `/datasets/{dataset_id}/analysis` | Run one deterministic analysis plan |
| `DELETE` | `/datasets/{dataset_id}` | Delete the session immediately |

Metadata `columns[].data_type` reports the stored Pandas dtype. Use `/schema` for the coarse analysis kind that plan validation actually enforces.

## Analysis

The analysis engine is deterministic. A caller submits a declarative *plan*; the engine validates it, compiles it to one parameterized DuckDB statement, executes it against the stored snapshot, and returns the computed rows plus evidence. No language model is involved, no SQL is accepted from the caller, and no generated Python is executed.

Pipeline: plan → schema validation → column allowlist validation → restricted compilation → bounded execution → result validation.

```powershell
curl -X POST "http://127.0.0.1:8000/datasets/<dataset_id>/analysis" `
  -H "Content-Type: application/json" `
  -d '{"operation":"group_by","group_by":["region"],"aggregations":[{"function":"sum","column":"amount"}],"sort":[{"column":"sum_amount","direction":"desc"}],"limit":10}'
```

### Operations

| `operation` | Required fields | Result |
| --- | --- | --- |
| `count_rows` | — | `row_count` |
| `count_distinct` | `column` | `count_distinct_<column>` |
| `sum` / `average` / `median` | `column` (numeric) | `<operation>_<column>` |
| `min` / `max` | `column` (numeric or date) | `<operation>_<column>` |
| `group_by` | `group_by` and/or `date_grouping`, plus `aggregations` | one row per group |
| `top_n` | same as `group_by`; ranks by the first aggregate when `sort` is omitted | one row per group, truncated |
| `missing_values` | optional `column`; omit it to report every column | `column`, `missing_count`, `missing_percentage`, `total_rows` |

Aggregate functions inside `aggregations` are `count`, `count_distinct`, `sum`, `average`, `median`, `min`, `max`. `count` without a column is `COUNT(*)`.

### Filters

Filters are combined with `AND`. Each operator is only valid for column kinds where it has a clearly defined meaning:

| Operator | numeric | datetime | boolean | string |
| --- | :-: | :-: | :-: | :-: |
| `eq`, `ne` | yes | yes | yes | yes |
| `gt`, `gte`, `lt`, `lte` | yes | yes | — | — |
| `between` | yes | yes | — | — |
| `in`, `not_in` | yes | yes | yes | yes |
| `contains`, `starts_with` | — | — | — | yes |
| `is_null`, `is_not_null` | yes | yes | yes | yes |

Ordering is rejected for boolean columns (it has no meaning) and for text columns (it would depend on collation). Use a numeric or date column for ranges.

Values must match the column kind exactly and are never coerced. Numbers for numeric columns, booleans for boolean columns, strings for text columns. `NaN` and infinity are rejected as filter values. Integer filter values must satisfy `|value| <= 2^53` (9007199254740992): beyond that, DuckDB's comparison against a float column rounds the integer to a double, so distinct integers can match the same row. Larger integers are rejected by the `Filter` model itself, so an API request receives HTTP 422 during validation; the dataset-aware layer repeats the check as defense in depth. They are never converted to floats or truncated. `in` and `not_in` accept 1–50 non-null values of one kind; `between` accepts exactly two values and requires the lower bound to come first.

NULL semantics are SQL semantics: `in` and `not_in` never match a NULL cell, while `ne` compiles to `IS DISTINCT FROM` and therefore does match NULL.

#### Date values

Date filters accept naive ISO-8601 only:

- `YYYY-MM-DD`
- `YYYY-MM-DDTHH:MM`
- `YYYY-MM-DDTHH:MM:SS`
- `YYYY-MM-DDTHH:MM:SS.ffffff`

Month-only strings (`2024-01`), locale formats (`01/02/2024`), timezone offsets (`2024-01-01T00:00:00Z`), and natural language are rejected. Dataset timestamps are stored without a timezone, so accepting an offset would silently shift the comparison.

### Date grouping

`date_grouping: {"column": "order_date", "granularity": "month"}` with granularity `day`, `week`, `month`, `quarter`, or `year`. The output column is named `<column>_<granularity>`.

### Plan limits

| Bound | Value |
| --- | ---: |
| `limit` (result rows) | 1–1000, default 100 |
| `group_by` columns | 3 |
| `aggregations` | 8 |
| `filters` | 10 |
| `sort` keys | 3 |
| `in` / `not_in` values | 50 |

Plans with unknown operations, extra fields, negative or oversized limits, unknown columns, mismatched column kinds, or invalid filters are rejected. Shape errors return `422`; dataset-level errors return `400 invalid_analysis_plan`.

### Result shape

Every response includes `operation`, `columns_used`, `group_by`, `date_grouping`, `filters_applied`, `source_row_count`, `matched_row_count`, `result_row_count`, `rows`, `execution`, `evidence`, and `limitations`. `evidence` states how the number was produced. Each `filters_applied` entry contains only `column` and `operator` — never the filter value.

`execution` contains the generated SQL, `parameter_count`, `duration_ms`, `row_limit`, and `truncated`. `duration_ms` covers the whole operation, including the matching-row count.

**Compatibility note:** `execution.parameters` and `filters_applied[].value` were removed from the public response. Bound parameter values are the caller's own filter values and can contain business identifiers or personal data, so they are neither echoed back nor written to application logs; `parameter_count` preserves the shape of the statement for debugging without disclosing a value. Clients that read `execution.parameters` must switch to `parameter_count`, and clients reading `filters_applied[].value` should drop that field. The generated SQL remains available and contains only `?` placeholders and the caller's own column names.

### Analysis security boundaries

- Column references must exactly match the dataset's column allowlist; unknown names are rejected before any SQL exists.
- Identifiers are additionally double-quoted with embedded quotes doubled.
- Every filter value is bound as a query parameter, never interpolated.
- Function names, operators, date granularities, and sort directions come from closed allowlists.
- The compiler only emits a single `SELECT`/`WITH` statement; the executor refuses anything containing `;` or not starting with `SELECT`/`WITH`.
- DuckDB runs in-memory with `enable_external_access=false`, so file and network access are blocked. Extension autoloading and unsigned extensions are disabled.
- Each analysis uses a fresh connection, `threads=1`, a bounded memory limit, and one deadline for the worker-backed query phase. The connection is created and closed on the worker thread that runs the statements; the caller never closes it, so a timed-out query is never closed underneath itself. When the deadline expires the caller interrupts the connection and waits a grace period, then returns `504`.
- The deadline is calculated before validation and frame preparation, so column description, plan validation, compilation, and Pandas preparation consume the same budget. Those steps run synchronously on the calling thread and cannot be interrupted by the watchdog. If preprocessing finishes after the deadline, the worker-backed query phase may never start and the request can time out immediately. The configured timeout is therefore **not** a hard wall-clock bound on preprocessing.
- At most `DATAPILOT_MAX_CONCURRENT_ANALYSES` analyses run at once. A slot is held until the worker that owns it terminates, so a query that outlives its deadline keeps its slot rather than freeing it early. Further requests return `503 analysis_capacity_reached` rather than queueing indefinitely.

### Analysis limitations

- Null inputs are ignored by SQL aggregates; an aggregate over only null values is reported as `null`, never as `0`.
- Non-finite numeric values in the data (`NaN`, `infinity`) are treated as missing, matching how they are serialized. A non-finite value is never returned in a result.
- Missing-value analysis counts null cells. Empty strings are not treated as missing.
- There is no forecasting, imputation, outlier removal, or statistical inference.
- Results describe the stored snapshot. Editing the source file after upload does not change the session.

## Resource defaults

| Setting | Default | Purpose |
| --- | ---: | --- |
| `DATAPILOT_MAX_UPLOAD_SIZE_BYTES` | 10 MiB | Maximum uploaded file size |
| `DATAPILOT_MAX_MULTIPART_OVERHEAD_BYTES` | 64 KiB | Additional bounded HTTP multipart request body |
| `DATAPILOT_MAX_DATASET_ROWS` | 100,000 | Maximum data rows (header excluded) |
| `DATAPILOT_MAX_DATASET_COLUMNS` | 200 | Maximum columns |
| `DATAPILOT_MAX_DATASET_CELLS` | 2,000,000 | Maximum rectangular cells, including the header |
| `DATAPILOT_MAX_CELL_TEXT_LENGTH` | 10,000 characters | Maximum text in an individual cell |
| `DATAPILOT_MAX_XLSX_ZIP_MEMBERS` | 1,000 | Maximum entries in the XLSX ZIP archive |
| `DATAPILOT_MAX_XLSX_UNCOMPRESSED_SIZE_BYTES` | 100 MiB | Maximum total declared uncompressed XLSX size |
| `DATAPILOT_MAX_XLSX_COMPRESSION_RATIO` | 100 | Maximum per-member compression ratio |
| `DATAPILOT_MAX_ACTIVE_DATASET_SESSIONS` | 50 | Maximum active sessions |
| `DATAPILOT_MAX_DATASET_STORAGE_BYTES` | 500 MiB | Maximum combined stored dataset payload |
| `DATAPILOT_DATASET_SESSION_TTL_SECONDS` | 3,600 seconds | Session lifetime |
| `DATAPILOT_DATASET_CLEANUP_INTERVAL_SECONDS` | 300 seconds | Background cleanup interval |
| `DATAPILOT_DATASET_STORAGE_DIR` | System temporary directory / `datapilot-sessions` | Managed session root |
| `DATAPILOT_ANALYSIS_TIMEOUT_SECONDS` | 10 seconds | Deadline started before preprocessing; bounds the remaining worker-backed query phase, not preprocessing itself (max 120) |
| `DATAPILOT_ANALYSIS_MEMORY_LIMIT_MB` | 512 MiB | DuckDB memory limit per analysis |
| `DATAPILOT_MAX_CONCURRENT_ANALYSES` | 2 | Simultaneous analyses; further requests get `503` |

The HTTP request limit includes only the configured multipart allowance beyond the file limit. For every HTTP request the declared `Content-Length`, when present, is checked against the configured request limit and an oversized declaration is rejected with `413` before the body is read. Actual streamed bytes are counted as the application consumes the ASGI request body: oversized bodies consumed on `/datasets` return `413 upload_too_large`, and oversized bodies consumed elsewhere return `413 request_too_large`. A chunked request whose body the handler never reads is not fully measured by this middleware, because no chunks are observed. The per-file limit is also enforced while staging chunks to disk. This repository contains no reverse-proxy or web-server configuration, so no upstream request-body limit is configured here; configure one where the application is deployed if unread or unauthenticated request bodies are a concern. These controls do not replace operating-system disk quotas. This unauthenticated demo is intended for small, trusted datasets, not hostile multi-tenant workloads.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

If pytest cannot clean up its temporary directory on Windows, use a project-local base directory:

```powershell
.\.venv\Scripts\python.exe -m pytest --basetemp=.pytest_temp
```

## Layout

`src/datapilot/core` holds settings, errors, and logging. `src/datapilot/data` holds ingestion, profiling, and temporary sessions. `src/datapilot/analysis` holds the plan schema, validation, restricted compiler, and execution engine. `src/datapilot/api` is the FastAPI adapter. `src/datapilot/schemas` holds HTTP response shapes. `frontend/streamlit_app.py` is the Streamlit adapter. See [docs/architecture.md](docs/architecture.md) for the dependency boundaries.
