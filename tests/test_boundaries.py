"""Dependency boundaries for the foundation packages."""

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = PROJECT_ROOT / "src" / "datapilot" / "core"
API_ROOT = PROJECT_ROOT / "src" / "datapilot" / "api"
ANALYSIS_ROOT = PROJECT_ROOT / "src" / "datapilot" / "analysis"
AI_ROOT = PROJECT_ROOT / "src" / "datapilot" / "ai"
PREPARATION_ROOT = PROJECT_ROOT / "src" / "datapilot" / "preparation"
FRONTEND = PROJECT_ROOT / "frontend" / "streamlit_app.py"
FRONTEND_ROOT = PROJECT_ROOT / "frontend"


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", maxsplit=1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", maxsplit=1)[0])
    return roots


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_core_stays_free_of_adapters_and_engines() -> None:
    forbidden = {"fastapi", "streamlit", "duckdb", "pandas", "openai", "httpx"}
    for path in CORE_ROOT.rglob("*.py"):
        assert _imported_roots(path).isdisjoint(forbidden)


def test_api_does_not_import_streamlit() -> None:
    for path in API_ROOT.rglob("*.py"):
        assert "streamlit" not in _imported_roots(path)


def test_frontend_does_not_import_fastapi() -> None:
    assert "fastapi" not in _imported_roots(FRONTEND)


def test_frontend_never_imports_backend_implementation() -> None:
    """The UI reaches the backend over HTTP, never through its modules."""

    forbidden_roots = {"fastapi", "duckdb", "openai", "anthropic", "requests", "uvicorn"}
    forbidden_modules = {
        "datapilot.api",
        "datapilot.analysis",
        "datapilot.ai",
        "datapilot.data",
        "datapilot.core",
        "datapilot.schemas",
    }
    for path in FRONTEND_ROOT.rglob("*.py"):
        roots = _imported_roots(path)
        assert roots.isdisjoint(forbidden_roots), path
        for module in _imported_modules(path):
            for forbidden in forbidden_modules:
                assert module != forbidden, (path, module)
                assert not module.startswith(forbidden + "."), (path, module)


def test_frontend_never_renders_untrusted_html() -> None:
    for path in FRONTEND_ROOT.rglob("*.py"):
        assert "unsafe_allow_html=True" not in path.read_text(encoding="utf-8"), path


def test_chart_eligibility_stays_pure() -> None:
    """Chart eligibility is data logic: no Streamlit, no HTTP, no DataFrame."""

    path = FRONTEND_ROOT / "charts.py"
    assert path.exists()
    forbidden = {"streamlit", "httpx", "fastapi", "pandas", "datapilot"}
    assert _imported_roots(path).isdisjoint(forbidden)


def test_analysis_stays_free_of_adapters_and_model_clients() -> None:
    """The calculation path must never depend on an HTTP framework or an LLM."""

    forbidden = {"fastapi", "streamlit", "openai", "anthropic", "requests", "httpx"}
    for path in ANALYSIS_ROOT.rglob("*.py"):
        assert _imported_roots(path).isdisjoint(forbidden), path


def test_analysis_does_not_import_api_or_schemas() -> None:
    """Domain code must not depend on the HTTP adapter or HTTP shapes."""

    forbidden = {"datapilot.api", "datapilot.schemas"}
    for path in ANALYSIS_ROOT.rglob("*.py"):
        imported = {
            node.module
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.ImportFrom) and node.module
        }
        assert imported.isdisjoint(forbidden), path


def test_ai_stays_free_of_adapters_storage_and_engines() -> None:
    """The AI layer may use profiling, analysis contracts, and schemas only."""

    forbidden_roots = {
        "fastapi",
        "streamlit",
        "duckdb",
        "openai",
        "anthropic",
        "requests",
    }
    forbidden_modules = {
        "datapilot.api",
        "datapilot.analysis.engine",
        "datapilot.data.session_store",
    }
    for path in AI_ROOT.rglob("*.py"):
        roots = _imported_roots(path)
        assert roots.isdisjoint(forbidden_roots), path
        if path.name != "openai_provider.py":
            assert "httpx" not in roots, path
        for module in _imported_modules(path):
            for forbidden in forbidden_modules:
                assert module != forbidden, (path, module)
                assert not module.startswith(forbidden + "."), (path, module)


def test_analysis_does_not_import_the_ai_layer() -> None:
    for path in ANALYSIS_ROOT.rglob("*.py"):
        for module in _imported_modules(path):
            assert module != "datapilot.ai", path
            assert not module.startswith("datapilot.ai."), path


def test_explanation_service_does_not_execute_or_fetch() -> None:
    """The service orchestrates contracts only: no engine, no store, no HTTP."""

    path = AI_ROOT / "explanation_service.py"
    assert path.exists()
    modules = _imported_modules(path)
    forbidden = {
        "datapilot.analysis.engine",
        "datapilot.data.session_store",
        "datapilot.api",
        "fastapi",
        "httpx",
        "openai",
        "duckdb",
        "pandas",
        "streamlit",
    }
    for module in modules:
        for prefix in forbidden:
            assert module != prefix, (path, module)
            assert not module.startswith(prefix + "."), (path, module)


def test_history_logic_stays_free_of_streamlit() -> None:
    """History rules are data logic; only the view touches Streamlit."""

    path = FRONTEND_ROOT / "history.py"
    assert path.exists()
    assert "streamlit" not in _imported_roots(path)


def test_preparation_stays_free_of_adapters_providers_and_storage() -> None:
    """Preparation is data logic: no HTTP, no UI, no model, no storage, no engine.

    Pandas is allowed because execution is Pandas; the analysis engine is not,
    because preparation must not reach the DuckDB calculation path.
    """

    forbidden_roots = {
        "fastapi",
        "streamlit",
        "duckdb",
        "openai",
        "anthropic",
        "requests",
        "httpx",
        "uvicorn",
    }
    forbidden_modules = {
        "datapilot.api",
        "datapilot.ai",
        "datapilot.schemas",
        "datapilot.analysis.engine",
        "datapilot.data.session_store",
    }
    for path in PREPARATION_ROOT.rglob("*.py"):
        roots = _imported_roots(path)
        assert roots.isdisjoint(forbidden_roots), path
        for module in _imported_modules(path):
            for forbidden in forbidden_modules:
                assert module != forbidden, (path, module)
                assert not module.startswith(forbidden + "."), (path, module)


def test_preparation_never_evaluates_user_supplied_code() -> None:
    """A plan is data, never code: no eval, exec, compile, or dynamic import."""

    forbidden_calls = {"eval", "exec", "compile", "__import__"}
    for path in PREPARATION_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (path, node.func.id)
