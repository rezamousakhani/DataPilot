# DataPilot

**Turn business data into clear decisions.**

DataPilot is an AI-powered data analyst built as a portfolio project. You load a
CSV or Excel dataset (or one of the built-in synthetic samples), inspect its
quality, preview and apply cleaning steps as immutable versions, and ask
questions about it. Every number is computed by a deterministic backend engine —
DuckDB for analysis, Pandas for ingestion, profiling, and preparation. When AI
is enabled, the model chooses a validated plan and explains the computed
result; it never calculates a statistic or invents one.

The project is a modular monolith: a **FastAPI** backend owns all data,
analysis, AI, and storage logic; a **Streamlit** frontend is presentation-only
and talks to the backend over HTTP.

---

## What it does

| Capability | What you get |
| --- | --- |
| **Sample datasets & guided questions** | Three synthetic datasets (Retail Sales, E-commerce Customers, Support Operations) load through the normal upload API. Each ships with questions that run as deterministic demos or as AI questions. |
| **Deterministic demo without an AI key** | Guided questions execute fixed, validated plans through `POST /datasets/{id}/analysis`. Results are labelled **Deterministic Demo** and show the plan, generated SQL, and evidence. |
| **Generic deterministic Plan Builder** | On any active dataset, build a small validated plan from its actual schema — count, scalar aggregates, grouping, date buckets, and a typed filter — and run it through the same `/analysis` endpoint with no AI provider. |
| **AI analyst (optional)** | With `DATAPILOT_AI_ENABLED=true` and a provider key, plain-language questions go through plan → validation → deterministic execution → claim-validated explanation. |
| **Contextual follow-ups** | Bounded, dataset-scoped conversation turns let follow-up questions refer to earlier questions on the same dataset. Every new plan is re-validated; switching datasets or versions starts fresh, and context can be cleared without touching History. |
| **Automatic insights** | A deterministic insights engine discovers data-quality issues, statistical patterns, correlations, outliers, time trends, and business findings with traceable evidence. Optional AI narrative explains verified insights without inventing metrics. |
| **Professional PDF reports** | A backend ReportModel and ReportLab renderer produce a bounded, evidence-backed business analytics report in memory, with optional AI narrative and no raw-cell dumps. |
| **Data Explorer** | Column schema with analysis kinds and a bounded preview of the stored snapshot. |
| **Data quality** | Missing values, duplicates, numeric summaries, categorical top values, interquartile outliers, and a bounded correlation matrix — all from one profiling pass. |
| **Preparation & versioning** | Seven declarative operations with optional AI proposals, editable plans, preview-first Apply, idempotent operation IDs, copy-on-write immutable versions, and version history. |
| **Downloads** | Analysis results as CSV (built from the verified rows already returned) and dataset snapshots as CSV or XLSX. |
| **Session history** | Answered AI analyses are recorded in the browser session and can be revisited without re-running the model. |

## Screenshots

**No product screenshots are committed yet.** The implementation environment had
no browser automation tooling or Chromium available, and fabricated images were
not acceptable. To add real screenshots later, run the backend and Streamlit
locally (see [Quickstart](#quickstart)), load the Retail Sales sample, and
capture the Home, Dataset, Prepare, and Analyst pages into `docs/screenshots/`.

## Quickstart

The supported runtime is **Python 3.12**. The frontend and backend are separate
processes: start the API first, then Streamlit.

### Local — Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Terminal 1 — API
.\.venv\Scripts\python.exe -m uvicorn datapilot.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — UI
.\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py
```

### Local — macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"

# Terminal 1 — API
.venv/bin/python -m uvicorn datapilot.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — UI
.venv/bin/python -m streamlit run frontend/streamlit_app.py
```

Open <http://127.0.0.1:8501>. The API health check is
<http://127.0.0.1:8000/health> and interactive API docs are at
<http://127.0.0.1:8000/docs>. The frontend reads the backend URL from
`DATAPILOT_API_BASE_URL` (default `http://127.0.0.1:8000`).

### Docker Compose

The architecture is two processes, so `docker-compose.yml` runs two services
from one image: `api` (one Uvicorn worker) and `web` (Streamlit, pointed at
`http://api:8000`).

```bash
docker compose up --build
# UI:  http://127.0.0.1:8501
# API: http://127.0.0.1:8000/health
docker compose down
```

AI is off by default. To enable it, export `DATAPILOT_AI_ENABLED=true` and
`OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` / `DATAPILOT_AI_MODEL`)
before `docker compose up`. No secrets are baked into the image; `.env` files
are excluded by `.dockerignore`. Uploaded datasets live in the container's
temporary directory and expire on the normal session TTL, so nothing needs a
persistent volume for a demo.

## Guided demo (about two minutes, no AI key needed)

1. **Home** → **Dataset**. Click **Load Retail Sales**. The sample is uploaded
   through `POST /datasets`, exactly like your own file. The page shows 182
   rows, 11 columns, and the dataset expiry.
2. **Explorer** — inspect the column kinds (text, date, number, boolean) and a
   preview of the first rows.
3. **Prepare** — review the quality panel:
   - 2 duplicate rows, missing `discount_pct` and `customer_segment` values;
   - numeric summaries with outliers (two bulk orders);
   - categorical top values and a correlation matrix.
4. Build a plan: add **Drop duplicate rows**, click **Preview plan** (182 → 180
   rows), tick the confirmation box, and click **Apply plan**. The original
   dataset is untouched; a new version is created.
5. In **Version history**, click **Open this version** (or **Open the original
   dataset** to go back). The active version is now
   `retail_sales-prepared.csv` with 180 rows. The backend re-validates the
   sample's guided plans against this version, so compatible questions stay
   available and incompatible ones are hidden with a clear notice.
6. **Analyst** — the compatible **Example questions** appear below the question
   box. Select *"What is the total sales amount by region?"* and click **Run
   deterministic demo**. You get a labelled deterministic result, a bar chart,
   a CSV download, and an inspectable plan and SQL statement.
7. Optionally download the active dataset from **Dataset → Download this
   dataset** as CSV or XLSX.

To run the AI path, enable AI on the backend, type a question, and click
**Ask**. The same example questions can be sent to the AI planner.

## Sample datasets and guided questions

Three synthetic datasets live in [`samples/`](samples/README.md), each with
documented columns, data-quality issues, and six guided questions:

| Sample | Rows | Guided questions include | Quality issues to demo |
| --- | ---: | --- | --- |
| **Retail Sales** | 182 | Total sales by region; top categories; monthly sales trend; average sales for returned orders by channel; row count; missing-value report | 2 duplicate rows, missing discount/segment values, bulk-order outliers |
| **E-commerce Customers** | 152 | Average lifetime value by segment; top 5 countries; monthly signups; active Enterprise lifetime value; distinct countries; missing-value report | 2 duplicate rows, missing sessions/LTV/channel values |
| **Support Operations** | 162 | Average resolution time by team; top 3 teams by tickets; monthly ticket volume; High-priority satisfaction; reopened tickets; missing-value report | 2 duplicate rows, open-ticket gaps, long-running escalations |

Every question has a fixed analysis plan that uses only the existing analysis
vocabulary. Loading a sample attempts to validate all six plans against the
actual upload through `POST /datasets/{id}/analysis/validate`; backend failures
leave those plans unchecked and unavailable for execution. Valid plans remain
available when other plans are unchecked, and the sample tag is cleared only
when no valid guided plans remain. Preparation versions are revalidated before
their guidance is shown. `tests/test_samples.py` uploads each sample and
executes every plan against the real backend, so a question cannot silently
stop working.

## Deterministic demo vs AI analyst

- **Deterministic Demo** sends a fixed, validated plan to
  `POST /datasets/{id}/analysis`. It needs no model or credentials, is labelled
  "Deterministic Demo", and shows the exact plan, generated SQL, evidence, and
  limitations. It never fabricates an AI explanation.
- **Deterministic Plan Builder** works on any active dataset, including your
  own uploads. It offers a practical subset of the existing analysis vocabulary
  chosen from the backend schema, sends the plan to the same `/analysis`
  endpoint, and reuses the same result, evidence, chart, and CSV surfaces. It
  never writes SQL or executes user-provided code.
- **AI Analyst** sends the question to `POST /datasets/{id}/ask`. The backend
  asks the configured model for a structured plan, validates it against the
  dataset, executes it deterministically, and renders an explanation whose
  claims are checked against the computed result. Provider failure degrades to
  a truthful deterministic explanation, labelled as such.
- **Conversation context** is bounded per exact dataset id (TTL, turns, bytes,
  message size, and conversation count). Follow-up questions include prior
  user questions and a small deterministic assistant summary; old plans are
  never re-executed and every new plan is validated against the current
  dataset. Derived dataset versions start with empty context. Clearing context
  never deletes datasets or session History.
- Deterministic demo runs are not written to session History; History records
  answered AI analyses only.

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser"]
        UI["Streamlit workspace<br/>frontend/views/*"]
        Client["ApiClient (httpx)<br/>strict response parsing"]
        UI --> Client
    end

    Client -- "HTTP / JSON" --> API

    subgraph Backend["FastAPI modular monolith"]
        API["API routes<br/>datasets · preparations · analysis · ai"]
        Store["DatasetSessionStore<br/>temp sessions · versions · export"]
        Prep["Preparation engine<br/>Pydantic plan → Pandas copy"]
        Engine["Deterministic analysis engine<br/>plan → DuckDB SQL"]
        AI["AI layer (optional)<br/>planning · explanation validation"]
        API --> Store
        API --> Prep
        API --> Engine
        API --> AI
        AI --> Engine
        Store --> Disk[("Temp session files<br/>metadata + dataset.csv/xlsx/json")]
    end
```

- **Data flow:** `plan → dataset-aware validation → restricted SQL compilation →
  bounded DuckDB execution → result validation → UI rendering`.
- **Preparation** validates a plan by simulating the schema after each
  operation, then executes on a DataFrame copy. Apply writes a new immutable
  dataset directory; the source is never modified.
- **Quality** is a projection of the single profiling pass; no second engine.
- The frontend never imports backend modules and never computes a statistic;
  `tests/test_boundaries.py` enforces the import boundaries.

See [docs/architecture.md](docs/architecture.md) for the detailed contracts,
failure modes, and invariants.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health |
| `POST` | `/datasets` | Upload a `.csv` or `.xlsx` file; returns metadata |
| `GET` | `/datasets/{id}` | Session metadata |
| `GET` | `/datasets/{id}/preview?limit=20` | First rows (`limit` 1–100) |
| `GET` | `/datasets/{id}/schema` | Column names with analysis kinds |
| `GET` | `/datasets/{id}/profile` | Full profiling response |
| `GET` | `/datasets/{id}/quality` | Bounded aggregate quality report |
| `GET` | `/datasets/{id}/export?format=csv\|xlsx` | Download the stored snapshot (CSV/XLSX) |
| `POST` | `/datasets/{id}/preparations/plan` | Propose a validated preparation plan (AI only, never applies) |
| `POST` | `/datasets/{id}/preparations/preview?limit=20` | Preview a preparation plan (read-only) |
| `POST` | `/datasets/{id}/preparations/apply` | Store a plan as a new version (idempotent) |
| `GET` | `/datasets/{id}/versions` | Ancestor version chain, oldest first |
| `POST` | `/datasets/{id}/analysis/validate` | Validate a single plan against a dataset without executing it |
| `POST` | `/datasets/{id}/analysis/pipeline/validate` | Validate a bounded pipeline against a dataset without executing it |
| `POST` | `/datasets/{id}/analysis/pipeline` | Run one bounded multi-step analysis pipeline |
| `POST` | `/datasets/{id}/analysis` | Run one explicit deterministic analysis plan |
| `POST` | `/datasets/{id}/plan` | Ask a question; returns a validated plan (AI only, never executes) |
| `POST` | `/datasets/{id}/ask` | Plan, execute, and explain a question (AI only) |
| `GET` | `/datasets/{id}/insights` | Deterministic, bounded, evidence-backed automatic insights |
| `POST` | `/datasets/{id}/insights/narrative` | Optional AI narrative over verified insights (AI only) |
| `POST` | `/datasets/{id}/reports/pdf` | Compose and download a bounded PDF analytics report |
| `GET` | `/datasets/{id}/conversation` | Read the bounded conversation context for this dataset |
| `DELETE` | `/datasets/{id}/conversation` | Clear conversation context (datasets and History untouched) |
| `DELETE` | `/datasets/{id}` | Delete the session immediately |

Export returns the canonical stored file when it already matches the requested
format, otherwise serialises the stored frame in memory; expired or unknown
datasets return the same safe errors as every other read.

### Preparation operations

A plan is `{"version": 1, "operations": [...]}` with 1–20 operations. Shape
errors return HTTP 422; a plan that is valid in shape but wrong for the dataset
returns `400 invalid_preparation_plan`.

| `kind` | Fields | Effect |
| --- | --- | --- |
| `drop_duplicates` | `columns` (optional) | Keep the first row of each duplicate |
| `drop_missing` | `how` (`any`/`all`), `columns` (optional) | Drop rows with missing values in the selected columns |
| `fill_missing` | `column`, `value` | Fill a scalar into one column; datetime/timedelta columns and float-into-integer are refused |
| `trim_text` | `columns` | Strip plain text columns; categorical columns are refused |
| `drop_columns` | `columns` | Remove named columns; removing every column is refused |
| `rename_column` | `column`, `new_name` | Rename to a name that does not already exist |
| `filter_rows` | `column`, `operator`, `value`/`values` | Keep matching rows using `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `is_null`, `not_null` |

Bounds: 20 operations, 50 columns per operation, 50 list values, 1,000
characters per text value. Preview and Apply use the same engine. `operation_id`
is 8–64 characters from `[A-Za-z0-9_-]`; replaying the same plan under the same
id returns the original version with HTTP 200 and `created: false`; conflicts
return `409 preparation_conflict`.

The AI endpoint `/datasets/{id}/preparations/plan` turns a natural-language
request into the same strict plan vocabulary. It may receive an optional
`current_plan` draft for refinement; the returned plan is validated against
the dataset before it is returned. AI output is never executed: the Prepare page
keeps proposals separate from the editable plan, and data changes only after a
user adopts a proposal, previews it, and explicitly confirms Apply.

### Analysis operations

| `operation` | Required fields | Result |
| --- | --- | --- |
| `count_rows` | — | `row_count` |
| `count_distinct` | `column` | `count_distinct_<column>` |
| `sum` / `average` / `median` | `column` (numeric) | `<operation>_<column>` |
| `stddev` / `variance` | `column` (numeric), optional `sample` | `<operation>_<column>` |
| `percentile` | `column` (numeric), `percentile` 0–100 | `percentile_<column>` |
| `correlation` | `column` and `second_column` (numeric, distinct) | `correlation_<column>_<second_column>` |
| `min` / `max` | `column` (numeric or date) | `<operation>_<column>` |
| `group_by` | `group_by` and/or `date_grouping`, plus `aggregations` | one row per group |
| `top_n` | same as `group_by`; ranks by the first aggregate when `sort` is omitted | one row per group, truncated |
| `missing_values` | optional `column` | `column`, `missing_count`, `missing_percentage`, `total_rows` |

Aggregate functions: `count`, `count_distinct`, `sum`, `average`, `median`,
`min`, `max`. Filters combine with `AND`: `eq`, `ne`, `gt`, `gte`, `lt`, `lte`,
`between`, `in`, `not_in`, `contains`, `starts_with`, `is_null`, `is_not_null`
(operators are restricted by column kind; ordering is numeric/date only).
Date filters accept naive ISO-8601 only. Date grouping granularities: `day`,
`week`, `month`, `quarter`, `year`. Plan limits: result `limit` 1–1000,
`group_by` 3, `aggregations` 8, `filters` 10, `sort` 3, list values 50.

Statistical semantics: `stddev` and `variance` default to sample semantics
(`n - 1`, `sample: true`); `sample: false` selects population semantics (`n`).
Null and non-finite inputs are ignored. Sample operations require at least two
non-null numeric values and population operations at least one; insufficient
data returns `null`, while constant data returns `0`. `percentile` uses
continuous linear interpolation over non-null numeric values with `percentile`
inclusive in `[0, 100]`; no values returns `null`. `correlation` is Pearson
correlation over pairwise non-null numeric rows, requiring at least two rows and
non-zero variance in both columns; otherwise it returns `null`. No p-values,
significance tests, forecasting, or causal claims are produced.

Pipelines are bounded sequences of 1–8 steps sent to
`POST /datasets/{id}/analysis/pipeline` (or validated without execution at
`POST /datasets/{id}/analysis/pipeline/validate`). Each step has an `id`, an `input`
of `dataset` or an earlier step id, and one single-step `plan`; forward
references, cycles, duplicate ids, and the reserved id `dataset` are rejected.
Each step is validated against its input schema before execution, and a later
step can use only the output columns of its declared input. A step's bounded
output (respecting its `limit`) is what downstream steps receive. Pipeline
responses include every step's rows, execution metadata, evidence, limitations,
and output columns, plus pipeline-level evidence and provenance.

The `/ask` response is an answered envelope (verified explanation, deterministic
analysis, value-free plan summary) or an explicit unsupported envelope with one
of `unsupported_operation`, `ambiguous_question`, `insufficient_dataset_context`,
`unsupported_data_type`. AI errors use `ai_disabled` (503),
`ai_capacity_reached` (503), `ai_provider_error` (502), `ai_timeout` (504),
`ai_response_invalid` (502), `ai_plan_unusable` (422), `ai_request_invalid`
(422), `ai_planning_error` (500).

### Resource defaults

| Setting | Default | Purpose |
| --- | ---: | --- |
| `DATAPILOT_MAX_UPLOAD_SIZE_BYTES` | 10 MiB | Maximum uploaded file size |
| `DATAPILOT_MAX_DATASET_ROWS` / `_COLUMNS` / `_CELLS` | 100,000 / 200 / 2,000,000 | Dataset dimensions |
| `DATAPILOT_MAX_CELL_TEXT_LENGTH` | 10,000 | Maximum characters in a cell |
| `DATAPILOT_MAX_ACTIVE_DATASET_SESSIONS` | 50 | Maximum active sessions |
| `DATAPILOT_MAX_DATASET_STORAGE_BYTES` | 500 MiB | Combined stored payload |
| `DATAPILOT_DATASET_SESSION_TTL_SECONDS` | 3,600 | Session lifetime |
| `DATAPILOT_DATASET_CLEANUP_INTERVAL_SECONDS` | 300 | Cleanup interval |
| `DATAPILOT_DATASET_STORAGE_DIR` | system temp / `datapilot-sessions` | Managed session root |
| `DATAPILOT_ANALYSIS_TIMEOUT_SECONDS` | 10 (max 120) | Analysis deadline |
| `DATAPILOT_ANALYSIS_MEMORY_LIMIT_MB` | 512 | DuckDB memory limit per analysis |
| `DATAPILOT_MAX_CONCURRENT_ANALYSES` | 2 | Simultaneous analyses |

Uploads are `.csv` (UTF-8 / UTF-8 BOM) and `.xlsx` (first worksheet, cached
values only; formulas are never evaluated; macro-enabled files and `.xls` are
unsupported). The HTTP request body limit is the upload limit plus a bounded
multipart allowance.

## Key engineering decisions

- **AI proposes, deterministic code computes.** The model never produces a
  number; explanations cite coordinates that are validated against the computed
  result. Provider failures fall back to a truthful deterministic explanation.
- **Declarative plans, never SQL or code.** Analysis and preparation plans are
  closed Pydantic vocabularies; filter values are bound parameters and
  identifiers are allowlisted and quoted.
- **Preview-first preparation with explicit approval.** Apply requires a
  matching preview and a confirmation checkbox; retries reuse the same
  operation ID and stored plan, so a dropped response cannot create a second
  version.
- **Copy-on-write versions.** Every applied plan creates a new dataset ID with
  lineage; the original dataset is never mutated or deleted by preparation.
- **Session-scoped, bounded storage.** Datasets live in temporary directories
  with a one-hour TTL, cleanup loop, size/row/column/cell limits, and
  fail-closed validation.
- **Strict, safe frontend.** The frontend validates every response shape, shows
  fixed user-safe error messages, renders no raw HTML, and enforces chart
  eligibility from returned values (never from column names).
- **One worker.** Session locks, operation indexes, and analysis/AI slots are
  process-local; run exactly one Uvicorn worker.

## Configuration

Copy `.env.example` to `.env` only if you need overrides. Important variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATAPILOT_AI_ENABLED` | `false` | Enables `/plan` and `/ask`; requires a key |
| `OPENAI_API_KEY` | empty | Provider credential (never logged; masked in serialization) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible provider base URL |
| `DATAPILOT_AI_MODEL` | `gpt-4o-mini` | Model name |
| `DATAPILOT_AI_SHARE_AGGREGATE_RESULTS` | `true` | Share bounded computed result rows with the explanation model and bounded assistant summaries; when `false`, conversation context contains no result rows or counts |
| `DATAPILOT_AI_CONTEXT_TTL_SECONDS` | `1800` | Conversation context lifetime (sliding on each completed turn) |
| `DATAPILOT_AI_CONTEXT_MAX_TURNS` | `6` | Maximum prior turns retained per dataset |
| `DATAPILOT_AI_CONTEXT_MAX_BYTES` | `8192` | Maximum serialized conversation context bytes sent to the planner |
| `DATAPILOT_AI_CONTEXT_MAX_MESSAGE_CHARS` | `500` | Maximum stored question/assistant message characters |
| `DATAPILOT_AI_CONTEXT_MAX_CONVERSATIONS` | `50` | Maximum in-memory dataset conversations before oldest eviction |
| `DATAPILOT_AI_INSIGHT_NARRATIVE_BYTES` | `8192` | Maximum serialized verified-insight payload sent to the AI narrative model |
| Report PDF size | 8 MiB | Hard in-memory ceiling for one rendered PDF report |
| `DATAPILOT_INSIGHTS_MAX_INSIGHTS` | `20` | Maximum returned insights after deterministic ranking |
| `DATAPILOT_INSIGHTS_MAX_COLUMNS` | `50` | Maximum columns scanned for per-column and group findings |
| `DATAPILOT_INSIGHTS_MAX_CORRELATION_COLUMNS` | `15` | Maximum numeric columns passed to correlation before the matrix is computed |
| `DATAPILOT_API_BASE_URL` | `http://127.0.0.1:8000` | Frontend → backend URL (frontend process only) |
| `DATAPILOT_DATASET_SESSION_TTL_SECONDS` | `3600` | Session lifetime |
| `DATAPILOT_MAX_UPLOAD_SIZE_BYTES` | `10485760` | Maximum upload size |
| `DATAPILOT_MAX_DATASET_ROWS` / `_COLUMNS` / `_CELLS` | `100000` / `200` / `2000000` | Dataset dimension limits |
| `DATAPILOT_ANALYSIS_TIMEOUT_SECONDS` | `10` | Analysis deadline (worker-backed phase) |
| `DATAPILOT_MAX_CONCURRENT_ANALYSES` | `2` | Concurrent analyses before `503` |

`.env.example` is the canonical complete reference for supported variables and defaults; the table above highlights the settings most relevant to running the demo.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The suite is deterministic and offline: provider calls are replaced by fakes or
mock transports, and no credentials are needed. It covers ingestion, profiling,
quality, preparation validation/execution, versioning, idempotency, the analysis
engine, automatic insights, AI planning/explanation/narrative validation, HTTP
contracts, the Streamlit views via `AppTest`, sample data and plans, dataset
export, and an end-to-end journey test (`tests/test_e2e_demo_journey.py`).

`.github/workflows/ci.yml` runs `compileall` and the full test suite on Python
3.12 for pushes to `main` and pull requests.

## Current limitations

- **No authentication or multi-tenancy.** Dataset IDs are unguessable, not
  access-controlled. Run behind trusted access controls and configure TLS,
  request limits, and storage quotas for any public deployment.
- **No PDF or formatted report generation.** Results download as CSV and
  snapshots as CSV/XLSX; a reproducible PDF report is planned for a later phase.
- **AI is optional and requires a provider key.** Without it, the deterministic
  demo and all data/preparation features still work; the AI form explains how
  to enable it.
- **History is session-only and AI-only.** It lives in browser session state,
  keeps the newest 20 answered analyses, and is lost on refresh. Deterministic
  demo runs are not recorded there.
- **Single Uvicorn worker.** Process-local locks and counters do not coordinate
  across workers.
- **Follow-ups are bounded and session-memory only.** Conversation context is
  per exact dataset id, kept in backend process memory with TTL/turn/byte
  limits, and never inherited by derived versions.
- **Insights are descriptive heuristics, not prediction.** The insights engine
  reports bounded deterministic findings with evidence, confidence, and
  limitations. It does not perform forecasting, ML prediction, causal
  inference, or statistical significance testing; AI narrative only explains
  verified insights and falls back deterministically on failure.
- **No committed screenshots yet** (see [Screenshots](#screenshots)).
- **Docker image build was not exercised in the authoring environment** (no
  Docker daemon); `docker-compose.yml` is syntax-validated and CI runs the test
  suite directly.

## Repository layout

```text
src/datapilot/
  core/           settings, errors, redacting JSON logging
  data/           ingestion, profiling, session store (sessions, versions, export)
  preparation/    declarative plan schema, dataset-aware validation, Pandas execution
  analysis/       plan schema, validation, restricted DuckDB compiler, engine
  ai/             provider, planning, bounded explanation payload, claim validation, insight narrative
  insights/       bounded deterministic automatic insight discovery
  api/            FastAPI app, routes (datasets, preparations, analysis, ai), quality projection
  schemas/        strict HTTP and AI contracts
frontend/
  streamlit_app.py  navigation entry point
  api_client.py     HTTP contracts, strict response parsing
  samples.py        curated sample definitions and guided plans
  sample_guidance.py backend-validated guidance for derived versions
  plan_builder.py   pure deterministic plan payload builder
  export.py         safe CSV and filename helpers
  navigation.py     native cross-page links
  results.py        result layout, deterministic demo rendering, CSV download
  charts.py         pure chart eligibility
  prepare.py        preparation plan building and attempt helpers
  state.py          namespaced session state
  history.py        in-session analysis records
  views/            Home, Dataset, Explorer, Prepare, Analyst, History
samples/            synthetic CSV datasets + samples/README.md
docs/               architecture.md
tests/              pytest suite (unit, API, view, end-to-end)
Dockerfile, docker-compose.yml, .dockerignore, .github/workflows/ci.yml
```
