# DataPilot

Turn business data into clear decisions.

DataPilot turns questions about uploaded business data into validated analysis plans, deterministic results, and verified explanations. Phases 1–4 implement settings and safe logging, bounded CSV/XLSX ingestion and temporary sessions, a restricted DuckDB analysis engine, and optional AI planning and explanation behind FastAPI. Phase 5 adds the Streamlit workspace with results, charts, and session history. Phase 6 adds aggregate data-quality reporting, declarative preparation plans, deterministic preview/apply, and copy-on-write dataset versions. Pandas and DuckDB compute the data values; the model selects operations and claim coordinates, never numerical answers. The Streamlit frontend covers a backend/workspace home page, upload and removal, a read-only data explorer, the Prepare workspace, the AI analyst (question → validated plan → deterministic result → verified explanation) with tables and charts, and session-scoped history.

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

Copy `.env.example` to `.env` only when you need local overrides. AI is disabled by default. To enable it, set `DATAPILOT_AI_ENABLED=true` and a non-blank `OPENAI_API_KEY`; optionally configure `OPENAI_BASE_URL` for an OpenAI-compatible provider. Never commit `.env` or credentials. Install instructions are for deployment setup, not a requirement to upgrade an existing verified environment.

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

The frontend and the backend are separate processes. Start the API first, then Streamlit in a second terminal. The Home page reports backend connectivity, the backend URL, the active dataset, and how many analyses this session has recorded; it reads only `GET /health` and session state, never a dataset listing. The frontend reads the backend location from `DATAPILOT_API_BASE_URL` (default `http://127.0.0.1:8000`) and checks `GET /health` on the home page; it renders that page either way, so a missing backend is reported instead of crashing the UI. The Dataset page uploads a `.csv` or `.xlsx` file through `POST /datasets` and can delete the active dataset; the backend still enforces every format, size, and capacity limit. The Explorer page reads `GET /datasets/{id}/schema` and `GET /datasets/{id}/preview?limit=N` and renders both responses as returned: it shows the backend's column kinds and the first N rows (N is 10–100), and performs no calculation of its own. Because that endpoint is a head-of-table preview with no offset, the Explorer offers no pagination. The Prepare page reads the aggregate `GET /datasets/{id}/quality` report, assembles a declarative plan from allowlisted widgets, and sends it to `POST /datasets/{id}/preparations/preview` and `POST /datasets/{id}/preparations/apply`; it renders backend counts and rows only, and Apply requires explicit confirmation. `GET /datasets/{id}/versions` supplies the version list and switching targets. The Analyst page posts the question to `POST /datasets/{id}/ask` and renders only what the backend returns — the verified explanation, the deterministic result, and the plan summary — with no client-side computation. It requires `DATAPILOT_AI_ENABLED=true` and a provider key in the backend environment; when AI is disabled the page explains how to enable it instead of failing silently. The History page lists the analyses recorded during the session and re-renders a stored result on request.

### Results and charts

The Analyst result view labels the explanation source (`ai_assisted` versus `deterministic_fallback`), shows matched/result row counts and the operation, renders the returned rows in the backend's column order, and lists the plan facts the result depends on: grouping, date grouping, aggregations, applied filters (column and operator only), and sort order. Blank cells are missing values and are left blank; nothing is filled in. Long text is bounded to a readable column width and a wide table scrolls rather than breaking the layout.

At most one chart is drawn, chosen from the result shape, and only when the returned data supports it:

| Result shape | Chart | Eligibility |
| --- | --- | --- |
| `group_by` / `top_n` | Bar | First grouping column plus the first complete numeric measure; at most 30 distinct groups; `top_n` keeps the backend's ranked order |
| `missing_values` | Bar | `column` (text) against `missing_count` (numeric); at most 30 columns |
| Date grouping (`day`…`year`) | Line | The `<column>_<granularity>` values are text and already in chronological order; at least 2 periods |

A column counts as a measure only when every returned value for it is a finite number (`bool` excluded), never because of its name; when `/schema` reports a contradicting kind, the column is disqualified. Scalar results, truncated `group_by` results, results with a repeated group, and results with too many categories are not charted; the view says why instead. Charts plot exactly the returned rows — no re-aggregation, re-sorting, zero-filling, or inferred points — and the backend's row order is preserved (`top_n` is never silently re-ranked).

The last answer is kept in session state, tagged with the dataset that produced it, so a rerun (for example a chart hover) neither loses the result nor re-sends the question. It is shown only while that dataset is active, and a new submission clears it before the request starts, so a failed question cannot leave the previous answer looking like its own. The dataset schema is fetched once per dataset to validate chart eligibility; if that call fails, the answer still renders and charts fall back to the returned values alone.

### History

History is session-scoped and in memory only: nothing is written to disk and no database is involved. A new entry is recorded when an analysis is **answered**, holding the dataset id and filename, the question, the time it was asked, and the exact answered envelope (result, explanation, and plan summary). Unsupported questions and failed requests are never recorded as analyses, so history cannot show a refusal or an error as a result. Repeating a question creates a separate entry, and a Streamlit rerun never duplicates one. The newest 20 entries are kept.

Revisiting an entry renders the stored envelope. It makes no API call, does not re-run planning or the model, does not change the active dataset, and does not overwrite the live Analyst result. Entries from a dataset that is no longer active are marked as such — the dataset may have been deleted or expired — while the recorded result stays viewable exactly as it was computed. Switching or deleting the active dataset never removes history, and history never removes or changes a dataset. Clearing history is a separate, confirmed action and resets the confirmation checkbox for the next visit.

The History page labels every record as historical, and its selector names the dataset alongside the timestamp and question so entries from different datasets remain distinguishable.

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
| `GET` | `/datasets/{dataset_id}/quality` | Bounded aggregate quality report |
| `POST` | `/datasets/{dataset_id}/preparations/preview?limit=20` | Preview a preparation plan without storing it |
| `POST` | `/datasets/{dataset_id}/preparations/apply` | Store a preparation plan as a new dataset version |
| `GET` | `/datasets/{dataset_id}/versions` | Ancestor version chain, oldest first |
| `POST` | `/datasets/{dataset_id}/analysis` | Run one deterministic analysis plan |
| `POST` | `/datasets/{dataset_id}/plan` | Ask a question; returns a validated plan or an explicit refusal (AI only, never executes) |
| `POST` | `/datasets/{dataset_id}/ask` | Ask a question; plans, executes, and returns a verified explanation (AI only) |
| `DELETE` | `/datasets/{dataset_id}` | Delete the session immediately |

Both AI routes are registered regardless of configuration; when AI is disabled they return `503 ai_disabled` before dataset access. `/ask` executes only a dataset-validated plan. Its analysis values and explanation text come from the deterministic engine and renderer, not model arithmetic. Its `plan` is a public summary with value-free filter descriptions, not an executable plan; `/plan` retains the full executable plan contract.

Metadata `columns[].data_type` reports the stored Pandas dtype. Use `/schema` for the coarse analysis kind that plan validation actually enforces.

## Data preparation and versions

Phase 6 adds a declarative preparation vocabulary. A plan has `version: 1` and 1–20 operations. Shape errors (unknown operations, extra fields, duplicate column lists, non-finite or oversized values) return HTTP 422; a plan that is valid in shape but wrong for the dataset returns `400 invalid_preparation_plan`. Dataset-aware validation simulates the schema after each operation, so a rename or drop is visible to later steps.

| `kind` | Fields | Effect |
| --- | --- | --- |
| `drop_duplicates` | `columns` (optional) | Keep the first row of each duplicate; `null`/omitted compares all columns |
| `drop_missing` | `how` (`any`/`all`), `columns` (optional) | Drop rows with missing values in the selected columns |
| `fill_missing` | `column`, `value` | Fill a scalar into one column; datetime, interval, and timedelta columns are refused, as is a float fill for an integer column |
| `trim_text` | `columns` | Strip plain text columns; categorical columns are refused rather than retyped |
| `drop_columns` | `columns` | Remove named columns; a plan that removes every column is refused |
| `rename_column` | `column`, `new_name` | Rename one column to a name that does not already exist |
| `filter_rows` | `column`, `operator`, `value` or `values` | Keep matching rows using `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `is_null`, or `not_null` |

Ordered comparisons are numeric only. `in` and `not_in` preserve exact text values, including leading/trailing spaces, and skip blank lines in the frontend; a literal `""` means an empty string. In preparation, `eq`, ordered comparisons, `in`, and `not_in` never match a null; `ne` does, and `not_in` excludes nulls. A plan that leaves zero rows or zero columns is refused because the session format cannot store an empty dataset.

Plan bounds: 20 operations, 50 columns per operation, 50 `in`/`not_in` values, and 1,000 characters per text value.

`GET /datasets/{id}/quality` returns aggregate-only facts from the same profiling engine used elsewhere: row/column counts, missing cells, duplicate rows, per-column summaries, up to 20 numeric columns in the correlation matrix, and at most 100 warnings. Truncation is reported in the payload; quality never returns a dataset row, cell value, or storage path.

Preview is read-only: `POST /datasets/{id}/preparations/preview?limit=N` runs the plan on a copy, returns at most 100 rows (default 20), the resulting column kinds, per-operation row/column effects, the plan hash, and a `truncated` flag. It creates no dataset and changes no session state. Apply is a separate, explicitly confirmed action:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/datasets/<dataset_id>/preparations/preview?limit=20" `
  -H "Content-Type: application/json" `
  -d '{"version":1,"operations":[{"kind":"drop_duplicates"}]}'

curl.exe -X POST "http://127.0.0.1:8000/datasets/<dataset_id>/preparations/apply" `
  -H "Content-Type: application/json" `
  -d '{"operation_id":"op-20261213-01","plan":{"version":1,"operations":[{"kind":"drop_duplicates"}]}}'
```

`operation_id` is 8–64 characters from `[A-Za-z0-9_-]`. Applying the same plan under the same operation id to the same dataset replays the original version with HTTP 200 and `created: false`; a new version returns HTTP 201 and `created: true`. Reusing the id with a different plan or source, or replaying a result that has since expired, returns `409 preparation_conflict`. If the frontend cannot learn the outcome because of a timeout or unavailable backend, it marks the attempt uncertain and retries the **same stored plan and id**, never a different plan. Starting a new preparation is a separate explicit action.

Apply is copy-on-write: the source is never overwritten. The derived dataset gets a new id and records its parent id, plan hash, operation id, and bounded operation effects. `GET /datasets/{id}/versions` returns the live ancestor chain oldest-first and a `complete` flag; an expired or deleted ancestor makes the chain incomplete rather than silently changing its contents. Switching versions is a frontend session selection — the backend has no active-dataset pointer. The Prepare page can open any listed version and return to the original when it is still live. Because the chain is ancestor-only, a newly created child is not listed in its parent's history; the Apply result keeps its id visible and offers an explicit **Open this version** action until that state is reset.

A derived version is written as compact CSV when every value survives that round-trip, and otherwise as typed JSON. Stored metadata records the explicit type of every column, including categorical labels, ordering, and label dtype, so a reload restores the original types. Legacy metadata with only the word `category` is read-only and refused when it cannot be restored safely; new metadata is never written in that form. A loaded file whose columns or row count no longer match its metadata is refused instead of being served with wrong counts. The idempotency index keeps up to 500 accepted operations; a crash between writing a version and recording its id is reconciled on retry, and ambiguous or unreadable candidates fail closed. As with sessions and analysis slots, the store lock and index are process-local: run exactly one Uvicorn worker.

## AI planning and explanation

Supported workflow: upload → ask a question → validated plan → deterministic analysis → verified explanation. `/ask` loads one snapshot and uses it throughout; expiration or deletion after loading does not change that in-flight snapshot.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/datasets/<dataset_id>/ask" `
  -H "Content-Type: application/json" `
  -d '{"question":"How many rows are there?"}'
```

- `/plan`: request `{"question":"..."}`; success `{"status":"planned","plan":{...}}`, or `{"status":"unsupported","reason_code":"..."}`. It never executes. The returned plan includes filter values needed for execution; treat it as sensitive.
- `/analysis`: accepts an explicit `AnalysisPlan` and returns `AnalysisResult`. Its existing traceability contract includes compiler SQL with placeholders, never bound parameters.
- `/ask`: same question request; success `{"status":"answered","plan":{...},"analysis":{...},"explanation":{...}}`, or the same unsupported shape. The plan summary removes filter values. Analysis includes counts, result rows, grouping, value-free filters, `truncated`, `row_limit`, evidence, and limitations; it omits dataset ID and the entire execution block (SQL, parameter count, duration).
- Explanation is `{"text":"Analysis result:\n...","source":"ai_assisted","verified":true,"claims":[...]}`. On unusable output or provider failure it is `source: "deterministic_fallback"` with an empty claim list; the analysis still returns HTTP 200.
- Unsupported codes: `unsupported_operation`, `ambiguous_question`, `insufficient_dataset_context`, `unsupported_data_type`. Unsupported outcomes never execute or call the explanation model.

Planning receives the question, column metadata, and allowlisted rounded profile statistics; it receives no preview rows, frequent values, or full profile. Explanation receives counts, grouping, value-free filter descriptions, and a bounded prefix of computed result rows. **These computed rows can contain sensitive group labels.** `DATAPILOT_AI_SHARE_AGGREGATE_RESULTS=false` withholds all result rows from the provider, but does not suppress the locally returned analysis. Questions and column names are still sent. Review the provider's data policy before enabling AI.

The model returns 1–8 claims: `cell`, `displayed_max/min`, `global_max/min`, `count`, or `filter`. No model prose or value field is accepted. The exact payload sent is required at validation: omitted rows, unavailable columns, and withheld rows cannot be cited. Global claims require all returned coordinates for that column to be shared; engine-truncated global claims additionally require a non-null first row and matching compiler ordering. The prompt is more conservative and asks the model not to propose global claims for any partial view. Displayed extrema are checked against **all returned result rows**, not just the shared prefix.

Payload limits use compact JSON's final UTF-8 byte length. Original row indices and column names are never shortened or renumbered; lone surrogates are JSON-escaped for transport. Engine truncation and payload omission are separate flags. Metadata that cannot fit fails closed to a deterministic explanation. Column labels use injective visible escaping, including doubled literal backslashes; statements over 440 characters are rejected whole, and final explanation text is bounded to 4000 characters.

### AI configuration

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `DATAPILOT_AI_ENABLED` | `false` | Enable both AI endpoints; requires a key |
| `DATAPILOT_AI_MODEL` | `gpt-4o-mini` | Configured provider model |
| `OPENAI_API_KEY` | empty | Secret credential; settings serialize only set/unset |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Operator-controlled http(s) base URL; no embedded credentials/query/fragment |
| `DATAPILOT_AI_TIMEOUT_SECONDS` | 20 | HTTP operation timeout, maximum 120 seconds |
| `DATAPILOT_AI_MAX_QUESTION_CHARS` | 500 | Question cap, allowed 1–5000; schema hard cap 5000 |
| `DATAPILOT_AI_MAX_CONTEXT_BYTES` | 16384 | Planning context UTF-8 cap, allowed 1024–131072 |
| `DATAPILOT_AI_MAX_OUTPUT_TOKENS` | 800 | Token limit requested from provider, allowed 1–8192 |
| `DATAPILOT_AI_MAX_EXPLANATION_ROWS` | 25 | Shared result-row cap, allowed 0–200 |
| `DATAPILOT_AI_MAX_EXPLANATION_BYTES` | 8192 | Explanation JSON UTF-8 cap, allowed 1024–65536 |
| `DATAPILOT_AI_MAX_CONCURRENT_REQUESTS` | 2 | Shared planning/explanation slots per process, allowed 1–16 |
| `DATAPILOT_AI_MIN_ROWS_FOR_NUMERIC_STATS` | 5 | Suppress planning mean/std below this source-row count |
| `DATAPILOT_AI_SHARE_AGGREGATE_RESULTS` | `true` | Allow sharing bounded computed result rows |
| `DATAPILOT_AI_PLAN_ATTEMPTS` | 2 | Reserved compatibility setting; currently unused, does not enable retries |

One lifespan-owned HTTP client is shared by planning and explanation and closed at shutdown or initialization failure. The application explicitly disables provider retries and services never retry or repair model output. The standalone provider class retains its separately tested optional retry support. Provider responses are streamed under a 1 MiB decoded-byte ceiling; error/redirect bodies are discarded without reading. Redirects are not followed by the application-owned client.

### AI errors and limitations

Request/schema errors return sanitized HTTP 422; unknown sessions return 404 and malformed IDs 400. Planning errors use `ai_response_invalid` (502), `ai_provider_error` (502), `ai_timeout` (504), or `ai_plan_unusable` (422). Expected analysis errors keep the established analysis codes. AI slot saturation returns `503 ai_capacity_reached`, including when explanation cannot acquire a slot after computation; it is not a provider-failure fallback. Generic execution failures on `/ask` use a content-free `analysis_execution_failed` response.

Model relevance and interpretation are not guaranteed: an injection can influence which **valid** plan is chosen, but cannot widen the executable vocabulary or bypass validation. Numeric extreme comparisons are supported; mixed-type/text/date multi-row extrema may be rejected. There is no authentication, tenant authorization, provider live-service certification, or SLA. Run one worker behind trusted access controls; configure TLS/egress allowlists, upstream request limits, OS quotas, and external rate limiting before deployment. HTTP timeouts are not a hard end-to-end deadline (a slow trickle can extend a response). Clients must render labels and explanation as text, not trusted HTML; the Streamlit frontend does so and never enables raw HTML.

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

Every `/analysis` response includes `operation`, `columns_used`, `group_by`, `date_grouping`, `filters_applied`, `source_row_count`, `matched_row_count`, `result_row_count`, `rows`, `execution`, `evidence`, and `limitations`. `evidence` states how the number was produced. Each `filters_applied` entry contains only `column` and `operator` — never the filter value.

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

- Null inputs are ignored by SQL aggregates. Non-count aggregates over only null values return `null`; `COUNT` and `COUNT(DISTINCT ...)` return zero when no values qualify.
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
.\.venv\Scripts\python.exe -m pytest --basetemp=.pytest_temp/verification -p no:cacheprovider
```

## Layout

`src/datapilot/core` holds settings, errors, and logging. `src/datapilot/data` holds ingestion, profiling, and temporary sessions. `src/datapilot/preparation` holds the declarative plan schema, dataset-aware validation, and deterministic Pandas execution. `src/datapilot/analysis` holds the plan schema, validation, restricted compiler, and execution engine. `src/datapilot/ai` holds the provider, secure planning context, separate prompts/services, bounded explanation payload, claim validation, and rendering. `src/datapilot/api` is the FastAPI orchestration adapter. `src/datapilot/schemas` holds strict AI and HTTP contracts. `frontend/` is the Streamlit adapter: an HTTP client, session state, analysis history (`history.py`), pure chart eligibility (`charts.py`), the result renderer (`results.py`), plan/attempt helpers (`prepare.py`), and one module per view including `views/prepare.py`. See [docs/architecture.md](docs/architecture.md) for the dependency boundaries.
