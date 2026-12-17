# DataPilot architecture

DataPilot is a modular monolith. Phase 1 established configuration, safe logging, and package boundaries; Phase 2 added ingestion, profiling, and temporary sessions; Phase 3 added restricted deterministic analysis; Phase 4 adds optional AI planning, verified explanation, and `/ask` orchestration; Phase 5 adds the Streamlit frontend (upload, explorer, analyst, result presentation, and in-session history); Phase 6 adds aggregate quality reporting, declarative data preparation, and copy-on-write dataset versions; Phase 7 adds the demo experience: curated sample datasets with guided deterministic plans, quality-panel depth, analysis CSV download, dataset snapshot export, and packaging (Docker, CI, documentation). Phase 8 adds bounded multi-step analysis pipelines and advanced statistics (Step 1), bounded dataset-scoped conversational context for `/ask` (Step 2), and AI-assisted preparation planning with an editable preview-first workflow (Step 3). Data and analysis own computation. FastAPI owns HTTP orchestration; the frontend is a presentation-only HTTP client.

## Modules

| Module | Responsibility | May import |
| --- | --- | --- |
| `datapilot.core` | Settings, application errors, structured logging, secret redaction | Pydantic and the standard library |
| `datapilot.api` | HTTP adapter, health/dataset/analysis/plan/ask routes, lifespan and safe errors | Core, data, analysis, AI, schemas, FastAPI |
| `datapilot.data` | Safe CSV/XLSX ingestion, column typing, Pandas profiling, isolated temporary dataset sessions, snapshot export | `datapilot.core`, Pandas, openpyxl |
| `datapilot.preparation` | Declarative preparation plan schema, sequential dataset-aware validation, deterministic Pandas execution | `datapilot.core`, `datapilot.data`, Pandas |
| `datapilot.insights` | Bounded deterministic insight discovery over a dataset snapshot | `datapilot.core`, `datapilot.data`, `datapilot.schemas`, Pandas, NumPy |
| `datapilot.analysis` | Analysis plan schema, plan validation, restricted query compilation, bounded execution, structured results | `datapilot.core`, `datapilot.data`, Pandas, DuckDB |
| `datapilot.schemas` | Strict AI envelopes/claims and public HTTP contracts | Pydantic, analysis contracts |
| `frontend` | Workspace UI adapter: HTTP client, session state, chart eligibility, result rendering, sample catalog, safe export helpers, native page links | Streamlit, httpx; no `datapilot` implementation module |
| `datapilot.ai` | Provider, planning context/service, bounded explanation, validation and rendering | Core, profiling, analysis contracts/compiler, schemas; httpx only in `openai_provider.py` |

The API and the UI must not become two places that calculate results. Profiling lives in `datapilot.data.profiling`; analysis lives in `datapilot.analysis`. Adapters call these modules or use the API.

`datapilot.analysis` must never import `datapilot.api`, `datapilot.schemas`, FastAPI, Streamlit, or an LLM client. The calculation path has no knowledge of HTTP or of any model provider; this is enforced by `tests/test_boundaries.py`.

## System overview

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

The frontend and backend are separate processes in both local development and
Docker Compose. The backend holds every rule; the frontend only renders what
the API returns.

## Runtime boundaries

- Python 3.12 is the only supported interpreter. Dependencies are exact pins in `pyproject.toml` and are installed into `.venv`.
- Pandas provides ingestion, profiling, and column typing. DuckDB executes analysis queries. Neither is reachable from `datapilot.core`.
- Settings come from the environment and an optional `.env` file. AI defaults off and requires a key when enabled. `OPENAI_API_KEY` is a `SecretStr`; serialization reports only set/unset. Only the API lifespan extracts it to construct the provider. `.env.example` is the canonical complete configuration reference; README highlights the most relevant settings.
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

The plan has no expression tree, raw SQL field, arbitrary function, or free-form predicate. Every field is a closed enum, bounded list, column reference, or typed filter value. Model plans are untrusted and must pass both shape and dataset-aware validation. The analysis engine repeats dataset validation, so AI does not widen the query surface.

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

### Statistical semantics and bounded pipelines

`stddev` and `variance` use sample semantics by default (`sample: true`, denominator `n - 1`); `sample: false` selects population semantics (denominator `n`). Null and non-finite numeric inputs are ignored. Sample operations require at least two non-null values and population operations at least one; insufficient data returns `null`, and constant data returns `0`. `percentile` is continuous linear interpolation over non-null numeric values with `percentile` in `[0, 100]`; no values returns `null`. `correlation` is Pearson correlation over pairwise non-null rows, requiring at least two rows and non-zero variance in both columns; otherwise it returns `null`. No inferential statistics, p-values, significance tests, forecasting, or causal claims are produced.

`analysis/pipeline.py` defines a bounded sequence of 1–8 `PipelineStep` values. Each step has a unique lowercase id, an `input` of `dataset` or an earlier step id, and one existing `AnalysisPlan`. Shape validation rejects forward references, self-references, cycles, duplicate ids, reserved `dataset` ids, and excessive step counts before execution. Dataset-aware `validate_pipeline` walks steps in order, validates each plan against its declared input schema, derives the exact output schema with `validation.output_columns_for_plan`, and only then compiles and executes the sequence. The engine runs all steps on one worker connection and one concurrency lease under one deadline; each step's bounded output (its `limit`) becomes the next step's relation. No SQL, Python, expression tree, or free-form dependency is accepted. Pipeline results include per-step rows, execution metadata, evidence, limitations, and output columns, plus pipeline-level evidence and provenance.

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

Run exactly one Uvicorn worker. Streamlit is a separate process with its own session state and shares no dataset state with the API; it reaches the backend only over HTTP. Session locks, AI capacity, and analysis capacity are process-local. This is not an authenticated multi-tenant deployment; unguessable dataset IDs prevent accidental cross-selection, not unauthorized access by someone who knows an ID.

## Phase 4 request flow

```text
POST /datasets/{id}/ask {question}
  → load one dataset frame                              session_store
  → describe/profile locally; bounded allowlist JSON    ai/context
  → planning system + untrusted user message            ai/prompts
  → shared provider; strict Planned/Unsupported parse   ai/planning
  → dataset-aware validate_plan                         analysis/validation
  → Unsupported: return 200, no execution/explanation
  → validated plan + same frame                         analysis/engine
  → AnalysisResult (locally computed values)
  → bounded result projection                           ai/explanation_context
  → separate explanation prompt + same provider         ai/explanation_service
  → strict ExplanationDraft (1–8 references only)
  → explain(draft, original result, ordering,
            payload=the exact projection sent)          ai/explanation
  → deterministic RenderedExplanation
  → AskAnswered with value-free AskPlan/AskAnalysis      API adapter
```

`/plan` stops after planning and returns the full executable plan or bounded pipeline (including filter values), or an enumerated unsupported outcome. `/analysis` remains the single-plan endpoint and retains the Phase 3 `AnalysisResult` response, including compiler SQL with placeholders; `/analysis/pipeline` accepts pipelines and returns `AnalysisPipelineResult` with per-step provenance. `/analysis/validate` validates a single plan without executing it; `/analysis/pipeline/validate` does the same for pipelines. `/ask` returns an answered or unsupported discriminated union. Its plan summary removes filter values and represents a pipeline as `operation: "pipeline"` with step summaries; its analysis is the final step projected to `AskAnalysis` with pipeline provenance in evidence and limitations, and it omits dataset ID and execution internals. Neither AI route accepts SQL/code or adds an engine. Blocking provider, storage, and execution calls run off the event loop. `GET /datasets/{id}/conversation` reads the bounded turns for that dataset; `DELETE /datasets/{id}/conversation` clears them without touching the dataset or frontend History. Both validate that the dataset session is live. `GET /datasets/{id}/insights` returns bounded deterministic insights; `POST /datasets/{id}/insights/narrative` recomputes the same verified insights and returns an optional validated AI narrative, returning the standard `ai_disabled` error when AI is off and a deterministic fallback when the provider fails or the draft is unsafe.

### Bounded conversation context (Phase 8 Step 2)

`ai/conversation.py` owns a process-local, thread-safe `ConversationStore` keyed by exact dataset id. Every state has an epoch; expiry, clearing, or deletion advances/removes it, so an in-flight request's append is a no-op after a reset rather than resurrecting old context. Concurrent appends are serialized under one lock and bounded atomically. The store bounds TTL, turns, serialized bytes, message characters, and total conversations; oldest turns are pruned deterministically.

On `/ask`, the route snapshots the dataset's turns, passes them to `PlanningService.plan(..., conversation=...)`, and only appends a completed turn after execution and explanation succeed and the dataset is still live. Unsupported, failed, or deleted-dataset requests do not append. The planning service re-bounds the conversation before the provider call and embeds it as an explicitly untrusted JSON section; the system prompt instructs the model to treat prior turns as history only, never re-use an old plan, always produce a fresh plan validated against the current dataset, and return `ambiguous_question`/`insufficient_dataset_context` when a follow-up lacks context. Newly completed assistant summaries are deterministic at storage time: with `ai_share_aggregate_results=false` a turn stores only the neutral `WITHHELD_SUMMARY` (no rows, counts, or plan output); when enabled it stores plan metadata, value-free filter descriptors, counts, and at most three verified aggregate rows, never SQL, bound filter values, or raw dataset rows. Previously stored summaries created while sharing was enabled remain unchanged in `ConversationStore`; when sharing is currently disabled, `PlanningService` and `GET /conversation` project every stored assistant summary to `WITHHELD_SUMMARY`, and re-enabling sharing exposes only those originally stored with permission. Turns stored while sharing was disabled remain `WITHHELD_SUMMARY` after re-enabling. Derived dataset versions have a different dataset id and therefore start with empty context; the parent's context remains scoped to the parent.

### Module responsibilities and lifecycle

- `ChatProvider` is a tiny protocol returning immutable `ProviderResult`. Only `openai_provider.py` imports httpx; no vendor SDK is used.
- `PlanningService` profiles locally, builds bounded context, normalizes optional conversation context to configured limits, invokes the provider once, strictly parses, and validates. It does not execute or repair a plan.
- `ConversationStore` keeps bounded, dataset-scoped turns in process memory; it has no provider, HTTP, storage, or frontend dependency.
- `InsightNarrativeService` receives only the verified `DatasetInsightsResponse`, sends an allowlisted byte-bounded payload, validates strict JSON, ids, bounded text, forbidden causal/predictive/significance wording, and numeric tokens against the payload, and falls back deterministically on any failure.
- `ExplanationService` receives the original question, validated plan, and computed result. It builds the payload once and passes that same mapping to `explain` with `compiler.effective_ordering(plan)`; it performs no statistics or execution.
- Services never import FastAPI, storage, or the analysis engine. Analysis never imports AI, HTTP adapters, or response schemas. Boundary tests enforce this separation.
- Lifespan creates one provider only when AI is enabled, shares it and one bounded semaphore across planning/explanation, starts cleanup, and closes the owned client on shutdown or failed initialization. Borrowed clients in isolated provider tests remain caller-owned.
- The application explicitly sets zero provider retries. Services never retry; `ai_plan_attempts` is a reserved, unused compatibility setting. The standalone provider's optional retry support remains tested independently.
- HTTP responses are streamed and decoded under a 1 MiB byte ceiling before JSON parsing. Error and redirect bodies are closed without being read. The owned client does not follow redirects. Timeout exceptions and malformed/deeply nested responses become content-free application errors.
- Planning/explanation share at most two slots by default; saturation returns 503 rather than queuing. Analysis separately defaults to two leases held until workers terminate. No semaphore is released merely because an awaiting request is cancelled while the worker is still running.

The dataset frame is loaded once per `/ask`. Planning and execution see the same in-memory snapshot; a session deleted or expired after loading does not invalidate that in-flight frame. New requests must still find a live session. The frame can remain resident while planning waits, so upstream request/rate limits are required in addition to the application slot limits.

### Context, payload, and privacy

Planning context contains schema, counts, missing percentages, optional distinct counts, and rounded mean/std when the minimum row threshold is met. It excludes preview rows, frequent values, and raw profiles. To fit its byte cap, the builder drops statistics, then distinct counts, then whole columns; identifiers are not shortened. Dataset-aware plan validation still uses the full schema.

Explanation context allowlists operation, counts, exact output names, grouping, value-free indexed filters, engine truncation/row limit, and a bounded prefix of computed rows. It excludes generated SQL, parameters, provider data, dataset identity, and evidence prose. `share_aggregate_results=false` withholds all result rows from the provider, not the response to the caller. Questions, column names, grouping, and counts are still shared. Group labels in computed rows may be sensitive; this policy is not anonymization.

Conversation context is stricter: prior user questions are preserved as untrusted text. When `ai_share_aggregate_results=false`, newly completed turns store only `WITHHELD_SUMMARY` (no rows, counts, plan output, or analytical details), and provider prompts and `GET /conversation` responses replace every previously stored assistant summary with that neutral withheld representation; previously permitted summaries remain unchanged in `ConversationStore` for possible later re-enabling. When sharing is enabled, newly stored summaries contain only bounded plan metadata and at most three verified aggregate rows, and only summaries originally stored with permission become visible again. Bound filter values, SQL, parameters, raw dataset cells, and paths never enter conversation context.

JSON uses fixed insertion order, compact separators, no NaN, ordinary UTF-8, and JSON escapes for lone surrogate code units. The byte budget is `len(serialize_context(payload).encode("utf-8"))` for exactly the JSON embedded in the prompt, not Python character count or the whole prompt envelope. Retained rows keep their original indices; no identifier is truncated. Mandatory metadata that cannot fit raises `ValueError`, which the service converts to fallback without a provider call.

`engine_truncated` means the engine returned only a prefix of its complete query result. `payload_truncated` means fewer than all returned rows are shared. `omission_reason` independently records none, row_limit, byte_limit, or aggregates_not_shared. These do not change result coordinates or imply withheld data is evidence.

### Claim validation and rendering

`ExplanationDraft` rejects unknown fields, coercion, model prose/values, and more than eight claims. Supported kinds are cell, displayed/global min/max, count, and filter. Validation always reads values from the original result, never the payload's copy.

Supplying `payload` gates both row and column membership. Declared output columns intersect each shared row's keys, duplicate/malformed coordinates fail closed, and a withheld-row policy exposes nothing. The service always supplies the exact payload; omitting it is retained only for backward-compatible local Step 9 callers. Counts and filters remain available because the builder never omits that mandatory metadata.

Global claims additionally require the claimed column in every returned row's exposure. Partial payloads cannot bypass this rule using ordering. For a fully exposed but engine-truncated result, a global claim still needs row zero, the claimed column as the leading compiler order term, matching direction, and a non-null value; available rows are checked as well. Displayed extrema are checked against all returned result rows, so a visible local maximum that is not the returned maximum is rejected. Multi-row comparisons are numeric only to avoid Python/database collation differences. The explanation prompt is deliberately more conservative about global claims than this local ordering proof.

Column labels visibly escape Cc/Cf/Zl/Zp/Cs code points and double literal backslashes, then double embedded identifier quotes; distinct labels remain distinct. Value tokens normalize unprintable characters and bound string display to 120 characters. Labels and statements are not truncated: statements exceeding 440 characters are rejected. Whole statements are assembled under the 4000-character final contract, keeping text and accepted claims synchronized.

### Errors and guarantees

Unsupported planning short-circuits with HTTP 200. Invalid requests/planning contracts never execute. Planning/provider failures use existing AI error codes; execution failures use analysis error codes. Unknown sessions/invalid IDs retain 404/400. Unexpected execution exceptions on `/ask` produce a content-free `analysis_execution_failed` error, not private exception text.

Explanation provider failure, invalid JSON/drafts, unrenderable or unexposed claims, and unbuildable payloads degrade to truthful deterministic fallback over the computed counts, returning the analysis with HTTP 200. Capacity and disabled/request errors are explicit 503/422, not provider-failure fallback. That is deliberate: an exhausted AI slot is an operational, retryable condition rather than an explanation failure, so `/ask` keeps it visible instead of masking saturation behind a 200 response, even when analysis has already completed. No raw upstream body, credential, or model prose is logged or returned. Application logging redacts known secret patterns; deployment-level HTTP/debug logging remains an operator responsibility.

Injection can affect relevance (which valid plan the model selects), but cannot supply arbitrary SQL/Python, bypass the closed analysis contract, invent rendered values, or cite hidden coordinates. Consumers must display API strings as text, not trusted HTML.

### Deployment and verification limits

This repository is suitable for the documented trusted, single-worker deployment only. It has no authentication, tenant ownership enforcement, distributed coordination, external rate limiter, reverse-proxy policy, or live-provider certification. Production operators must supply access control, TLS, request/rate limits, storage quotas, and egress policy; provider URLs are operator-controlled and may use HTTP for local testing. HTTP timeouts are operation/inactivity bounds, not an end-to-end SLA. Pandas preprocessing and response decompression are not hard process-memory quotas. Group-by ties with a non-unique explicit ordering retain the existing Phase 3 limitation; top-N appends deterministic tie-breakers.

## Data preparation (Phase 6)

Preparation is a second declarative vocabulary, deliberately separate from analysis plans and AI output. `datapilot.preparation.plan` defines strict Pydantic models for seven operations: drop duplicates, drop missing, fill missing, trim text, drop columns, rename a column, and filter rows. The plan carries `version: 1`, 1–20 operations, closed operators, unique column lists, bounded values, and a canonical SHA-256 hash. Nothing in the model accepts SQL, Python, a callable name, or a free-form predicate.

### Validation and execution

`datapilot.preparation.validation.validate_plan` simulates the schema after each operation. It rejects unknown columns, unsafe fill combinations, trimming of non-plain-text columns, removal of every column, and comparisons whose operator has no meaning for the column kind. `datapilot.preparation.operations.execute_plan` validates before copying, applies operations in order to a `DataFrame.copy()`, and refuses a zero-row or zero-column result. Effects contain counts and column names only; no row value is duplicated into metadata. Preview and Apply call the same engine, so a stored version is the plan that was previewed.

### AI-assisted planning (Phase 8 Step 3)

`POST /datasets/{id}/preparations/plan` converts one natural-language request into the same strict `PreparationPlan` vocabulary. `ai/preparation_planning.py` reuses the bounded dataset context builder, the shared provider and AI semaphore, strict discriminated-union envelope parsing, and `preparation.validation.validate_plan`; it never imports the execution engine. An optional `current_plan` draft is embedded as untrusted JSON so refinement can preserve valid manual edits, while the returned plan must still validate against the current dataset. Unsupported or ambiguous requests return one of the four existing reason codes instead of a guessed transformation.

The planner never previews, applies, or mutates data. The Streamlit Prepare page holds AI proposals separately from the current editable plan: a user must explicitly adopt or append a proposal, then preview the exact plan and confirm Apply. Existing manual operations can be reordered, removed, or edited in place; editing changes only the plan payload, so the same backend validation, preview-match check, idempotent Apply attempt, and derived-version lineage remain authoritative.

### Quality projection

`datapilot.api.quality` projects `profile_dataset` into the aggregate-only `/quality` contract. It adds no second engine: totals and percentages derive from profiled counts. Correlation is bounded to 20 numeric columns *before* matrix computation, and warnings are bounded to 100 entries. `truncated` is decided from the pre-bound numeric column count. No cell, row, frequent value, or storage path is returned.

### Preview, Apply, and idempotency

`POST /datasets/{id}/preparations/preview?limit=1..100` is read-only: it loads one snapshot, executes on a copy, serializes every sample cell through `json_safe_value`, and returns dimensions, column kinds, effects, warnings, the plan hash, and a truthful `truncated` flag.

`POST /datasets/{id}/preparations/apply` takes `{operation_id, plan}`. The store checks the operation index under one process-local lock before creating anything. An identical replay returns the original version with HTTP 200 and `created: false`; a different plan, different source, or an expired result returns `409 preparation_conflict`. A crash after the version is written but before the index is recorded is reconciled by matching operation id, source, plan hash, and loadability; multiple readable matches fail closed. The index keeps at most 500 accepted ids and refuses to forget one. The frontend preserves the id through uncertain attempts and retries the stored plan, never a changed one.

### Versions and storage

Apply creates a new immutable dataset id and stores `parent_dataset_id`, `plan_hash`, `operation_id`, and bounded effects. The source is read-only. A frame is written as CSV when all values survive that round-trip; otherwise it is written as typed JSON with tagged timestamps and durations. `column_types` records every dtype, including categorical labels, ordering, and label dtype, and `_restore_column_types` rebuilds it on load. Legacy metadata carrying only `category` is read-only and refused when it cannot be restored safely. `load_dataset` also checks that the restored columns and row count match metadata before serving the frame.

`GET /datasets/{id}/versions` walks parent links, returns the live chain oldest-first, and sets `complete: false` when an ancestor is missing, expired, cyclic, or beyond the depth bound. The backend has no active-dataset pointer: opening a version is a frontend session choice made only after that version's own metadata loads successfully. Deleting or expiring a dataset never rewrites another version. Because the response is an ancestor chain, a child is not listed in its parent's history; the Apply result keeps the new id visible and offers an explicit open action while that result remains in session state.

### Limits and failure modes

The store, operation index, analysis slots, and AI slots use process-local locks and counters, so the application supports exactly one Uvicorn worker. Session capacity, storage bytes, upload size, dataset dimensions, preview size, plan operations, operation id records, version depth, and quality payloads are all bounded. Partial uploads and failed applies remove the directory they created. Malformed metadata, links outside the managed root, unexpected session contents, and unreadable operation indexes fail closed. Version lineage can become incomplete when TTL cleanup removes an ancestor; the UI reports that state instead of guessing.

## Frontend presentation (Phase 5)

The Streamlit app is a pure presentation adapter. It reaches the backend only through `frontend/api_client.py`, holds no credential, imports no `datapilot` module, and computes no statistic. Boundary tests enforce the import rules and forbid `unsafe_allow_html=True`. The Home page is the only page that probes `GET /health`; it summarises the active dataset and the session's recorded-analysis count from session state and never requests a dataset listing.

```
frontend/
  streamlit_app.py  navigation entry point; builds and registers the six pages
  api_client.py     HTTP contracts; strict payload validation; value-free plan summary
  errors.py         typed failures with safe, fixed user messages
  state.py          one namespaced session-state namespace; dataset-scoped schema cache
  history.py        in-session analysis records: creation, ordering, validation
  charts.py         pure chart eligibility + chart rows (no Streamlit, no HTTP)
  results.py        result layout, deterministic demo rendering, CSV download
  prepare.py        pure plan construction and operation-id attempt helpers
  samples.py        curated sample definitions and their guided analysis plans
  sample_guidance.py backend-validated guidance for derived dataset versions
  plan_builder.py   pure deterministic plan payload builder
  export.py         safe CSV serialisation and filename sanitisation
  navigation.py     native cross-page links using the registered st.Page objects
  views/            home, dataset, explorer, prepare, insights, analyst, history (one page each)
```

### Automatic insights (Phase 8 Step 4)

`insights/engine.py` runs a bounded deterministic scan of the loaded frame without mutating it: duplicate rows, missing concentration, fully missing/constant/near-constant columns, high-cardinality and mixed-format columns, numeric skewness, IQR/3σ outlier screening, dominant categories, grouped totals/mean comparisons, bounded Pearson correlations, time-bucketed first-vs-last period trends, and non-negative value concentration. Each finding carries category, kind, severity, confidence with a basis note, columns, structured evidence, sample size, scope, detection method, and suggested action. At most `insights_max_columns` columns are scanned, at most `insights_max_correlation_columns` numeric columns enter correlation, per-kind caps limit candidates, and final output is deterministically ranked and capped by `insights_max_insights`; all findings are descriptive, with no causal, predictive, or significance claims. The frontend Insights page auto-loads findings, groups them by category, shows evidence and limitations, supports refresh, and offers optional AI narrative that never blocks deterministic insights.

### Professional PDF reports (Phase 9 Steps 1–2)

`schemas/reports.py` defines the strict, bounded `ReportModel`; `reports/composer.py` composes it from one dataset snapshot using existing profiling, quality, insights, and analysis services. `reports/projection.py` is the privacy boundary: raw previews, frequent-value lists, SQL, bound parameters, storage paths, and credentials are excluded; text values are redacted by default with an explicit bounded opt-in. `reports/renderer.py` renders the validated model to PDF bytes in memory with ReportLab Platypus: cover page, executive summary, dataset overview, quality, descriptive statistics, analysis tables/charts, insights, optional AI narrative, methodology, and page headers/footers. The renderer draws only values already present in the model, escapes all text, enforces an 8 MiB output ceiling, and performs no calculations, network calls, or file writes. `POST /datasets/{id}/reports/pdf` accepts the strict `ReportRequest`, composes and renders through app-lifespan services, and returns bounded PDF bytes with safe download headers and report metadata. The Streamlit Reports page sends only report options and optional saved plans, then downloads the returned bytes; it never sends precomputed results. Noto Sans Regular/Bold are bundled under `src/datapilot/reports/assets/` from the Noto Project (SIL Open Font License 1.1; see `NotoSans-OFL.txt`), providing consistent Latin/Greek/Cyrillic typography without system fonts.

### Result presentation

`results.render_result` labels the explanation source, shows matched/result counts and the operation, renders rows in the backend's column order, and states the plan facts that produced the result: grouping, date grouping, aggregations, filters (column and operator only — the plan summary carries no values), and sort order. A missing cell stays blank and is explained; nothing is filled, rounded, or re-derived. Long text columns are given a bounded width and wide tables scroll.

### Chart eligibility

`charts.plan_chart` returns at most one `ChartSpec` — the exact two charted fields of each returned row — or a `ChartPlan` note explaining why nothing is drawn. The rules are:

- **Measure detection is by value, not name.** A column is numeric only when every returned value is a finite number; `bool` is excluded. A `/schema` kind that contradicts the values disqualifies the column, and a numeric schema kind never rescues text values.
- **Bar** for `group_by`/`top_n` (first grouping column × first complete numeric measure) and for `missing_values` (`column` × `missing_count`). At most 30 distinct categories; repeated groups and repeated columns are rejected because a bar chart would merge them.
- **Line** only for a date grouping whose `<column>_<granularity>` values are text, already non-decreasing (no client-side reordering), at least two periods, and at most 200 points.
- **No chart** for scalar results, truncated `group_by` results (the prefix is not a ranking), a datetime group key shown as bars, or shapes with no numeric measure. Truncated `top_n` is charted, because "the first N rows" is the question, and its ranked order is preserved (`sort=False`).

Charts plot only returned rows. No aggregate, total, ranking, or interpolated point is computed in the frontend.

### State and failure handling

`LAST_ANSWER` stores the answered envelope together with the dataset id and the question that produced it. It is rendered only when that dataset is still active, so switching datasets hides it without destroying it, and a new submission clears it *before* the request so a failed question cannot leave the previous answer looking like its own. A rerun therefore neither loses the result nor re-sends the question.

The schema is fetched once per dataset and cached; a schema failure degrades to value-only eligibility instead of failing the answer. API failures reuse the typed frontend errors and fixed user messages — no backend body, stack trace, or internal detail is rendered. A chart shape the renderer cannot handle is caught at the presentation boundary and reported as "a chart could not be drawn", never as a lost result.

The Analyst page shows the backend's bounded conversation turns for the active dataset (fetched from `GET /datasets/{id}/conversation`), with a **Clear conversation** action that calls `DELETE` and clears only the live answer and displayed context; datasets and immutable History are untouched. `CONVERSATION` is in `ACTIVE_DATASET_KEYS`, so switching datasets clears the displayed context immediately, and the backend keys context by exact dataset id.

The Prepare workspace follows the same adapter boundary. Its AI planner displays backend proposals without adopting them automatically; adopting or appending a proposal only edits the displayed plan, and Apply remains a separate confirmed action. Its widget values become a restricted plan payload; the browser never changes a value, recomputes an effect, or decides plan validity. A preview authorises only the exact plan it was run for, and Apply is disabled until the user confirms that a new version will be created. `PREPARE_ATTEMPT` binds an operation id to one dataset and plan; timeout and unavailable failures mark the attempt uncertain, and the retry replays the stored request so a dropped response cannot create a second version. The client validates response identity as well as shape: metadata, preview, apply, and versions responses whose dataset id (or apply operation id) does not match the request are rejected as `INVALID_RESPONSE`. Version history is cached per active dataset, refreshes explicitly, and opens a target only after fetching that target's metadata; a failed fetch leaves the active dataset unchanged.

Tests drive the real `AppTest` widget tree and decode the chart element's Arrow data, so chart correctness is asserted against the rows the chart would actually draw.

### History

`history.HistoryEntry` is a frozen record of one answered analysis: dataset id and filename, question, timestamp, and a deep copy of the answered envelope. The copy is what makes history immutable — a later request cannot rewrite an earlier record through a shared row dictionary. Only answered envelopes can be recorded; `create_entry` rejects a refusal, so a failed or unsupported question can never be revisited as a result.

The list is newest-first, capped at 20 entries to bound session memory, and lives only in `ANALYSIS_HISTORY`. `valid_entries` treats session state as untrusted: a non-list, a foreign object, an incomplete entry, an unsupported answer, or a duplicated id is ignored rather than rendered, so a stale or hand-edited session cannot take the page down.

History is deliberately outside `ACTIVE_DATASET_KEYS`. Switching, clearing, or deleting the active dataset leaves it intact, and visiting it never calls `set_active_dataset`. The page renders a stored envelope through the same `results.render_result` used by the Analyst, but labels it as historical and shows a warning when the entry's dataset is not the active one (it may have been deleted or expired). It writes nothing except its own selection key, so it cannot overwrite the live answer. Clearing is confirmed and rotates the confirmation key, so the next visit starts unchecked.

`state.cached_schema` is dataset-scoped: a schema cached for one dataset is never returned for another, so chart eligibility for a historical entry uses that entry's schema or, failing that, the returned values alone.

Tests use controlled external providers/transports while running real internal schema validation, deterministic analysis, payload construction, preparation execution, and rendering. Schema, provider, planning, explanation, API, security, boundary, dataset, preparation, and concurrency suites run offline. Windows link-dependent skips and the existing TestClient deprecation warning are reported, not hidden. No forecasting or PDF reporting capability is implemented; Phase 5 adds the frontend presentation, Phase 6 the preparation/versioning workflow, and Phase 7 the demo experience described below.

## Demo experience (Phase 7)

### Samples and guided deterministic plans

`samples/` holds three synthetic CSV files (Retail Sales, E-commerce Customers, Support Operations) and a README documenting their columns, quality issues, and questions. `frontend/samples.py` defines the catalog and each question's fixed plan; it is pure data with no Streamlit or HTTP imports. The Dataset view uploads a sample through the normal `POST /datasets` path (`views/upload.py:load_sample`) and tags the resulting dataset id in session state (`ACTIVE_SAMPLE`). The tag is keyed by dataset id. Verified sample identity is also recorded in `SAMPLE_LINEAGE` when the sample is loaded and is propagated to derived versions when Apply succeeds; filenames are never used to infer identity. Sample load and `views/prepare.py:_open_version` both call `frontend/sample_guidance.py:resolve`, which attempts to validate every guided plan against the target dataset through `POST /datasets/{id}/analysis/validate`; the backend reuses `analysis.validation.validate_plan` and never executes the plan. Backend validation failures leave plans unchecked and unavailable for execution, while valid plans remain available when other plans are unchecked. Compatible questions are re-tagged for the derived dataset with a notice for any unchecked plans, and the tag is cleared with an explicit UI notice only when no valid guided plans remain. The Analyst page fails closed: only questions explicitly present in `SAMPLE_GUIDANCE` are shown, and missing, mismatched, or malformed guidance produces a notice instead of a fallback to all curated plans.

The Analyst view offers the active sample's questions. Selecting one fills the question box through a one-shot `ASK_DRAFT` value consumed at the top of the next render, which rotates the form nonce and gives the text area a fresh identity. **Run deterministic demo** sends the question's plan to `POST /datasets/{id}/analysis` through `ApiClient.run_analysis`, which parses the response into `DeterministicAnalysis` (the shared `AskAnalysis` projection plus the `execution` block). The result is rendered by `results.render_deterministic_result`, labelled **Deterministic Demo**, and shows the plan, generated SQL, evidence, and the same CSV download. No AI explanation is attached and `/ask` is untouched. Deterministic runs are not added to session History, which remains AI-only.

`tests/test_samples.py` uploads each sample and executes every guided plan against the real backend; `tests/test_frontend_sample_flow.py` drives the real `AppTest` widget tree for sample loading, question selection, deterministic runs, and AI-disabled guidance.

### Generic deterministic Plan Builder

The Analyst page also offers a compact Plan Builder for any active dataset, including user uploads. `frontend/plan_builder.py` is pure: it maps constrained widget choices into the backend's strict `AnalysisPlan` JSON shape, selecting operations and columns from the backend `/schema` response. The supported subset is `count_rows`, `count_distinct`, `sum`, `average`, `median`, `min`, `max`, `missing_values`, `group_by`, and `top_n`, with one optional typed filter using allowlisted operators per column kind. No SQL, Python, arbitrary column name, or operator is accepted from the widget payload, and the frontend performs no analysis itself.

Running the builder calls `ApiClient.run_analysis` (`POST /datasets/{id}/analysis`); the backend validates and executes the plan. The result is stored in `PLAN_BUILDER_RESULT`, tagged with the dataset id, and rendered through `results.render_deterministic_result`, so the existing table, chart, evidence, limitations, plan inspection, and CSV download surfaces are reused. This path never calls `/ask` and works with AI disabled. The curated sample experience remains separate and unchanged: sample questions still fill the AI form or run their fixed plans directly.

### Quality visibility, downloads, and navigation

`views/prepare.py` renders the quality fields the client already parsed: numeric summaries with interquartile outlier counts and bounds, categorical distinct counts with the most frequent values, and the correlation matrix with its truncation notice. Unavailable correlation is explained; nothing is recalculated in the frontend. The version table adds the short dataset id and an active-file caption from metadata already fetched.

Analysis results offer a CSV download built from the verified rows already returned (`frontend/export.py`, `results.py`); no analysis is re-run. `GET /datasets/{id}/export?format=csv|xlsx` returns the canonical stored file when it already matches the format. Otherwise the session is validated and a caller-owned frame snapshot is captured under the store lock; all serialization happens after the lock is released, so a large workbook cannot block other dataset operations. XLSX exports first apply a conservative, coarse output-size/cell-count gate of 24 estimated bytes per cell against `DATAPILOT_MAX_UPLOAD_SIZE_BYTES`, then check the final serialized bytes as well; oversize exports return `413 dataset_export_too_large`. The estimate is not a reliable memory bound. Serialization uses OpenPyXL write-only mode to reduce memory use, but Pandas may still buffer rows/cells, so the operation is not strictly constant-memory. Typed-JSON versions are supported through the same path, and the source is never modified. Expired, unknown, and malformed ids keep their existing errors. Response headers set a safe content type, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and a sanitized `Content-Disposition` with an ASCII fallback plus RFC 5987 UTF-8 name.

`frontend/navigation.py` renders native `st.page_link` controls using the current session's registered `st.Page` objects (stored in session state); isolated view renders simply skip the links. The Dataset page exposes sample loading, upload, snapshot download, and next-step links; Home, Explorer, Prepare, and Analyst point to the next step.

### Packaging

`Dockerfile` builds one image that installs the pinned package and copies the frontend and samples; `docker-compose.yml` runs two services from it (`api` on 8000, `web` on 8501 with `DATAPILOT_API_BASE_URL=http://api:8000`), keeping one process per container and the single-worker assumption. `.dockerignore` excludes `.env` files, virtual environments, tests, and caches. `.github/workflows/ci.yml` installs the project with dev dependencies on Python 3.12, byte-compiles sources, and runs the offline test suite with AI disabled. `tests/test_e2e_demo_journey.py` verifies the essential journey at the API level and the answered-analysis history path with a fake model provider.
