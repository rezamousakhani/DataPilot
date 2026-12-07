"""Dependency boundaries for the foundation packages."""

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = PROJECT_ROOT / "src" / "datapilot" / "core"
API_ROOT = PROJECT_ROOT / "src" / "datapilot" / "api"
FRONTEND = PROJECT_ROOT / "frontend" / "streamlit_app.py"


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", maxsplit=1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", maxsplit=1)[0])
    return roots


def test_core_stays_free_of_adapters_and_engines() -> None:
    forbidden = {"fastapi", "streamlit", "duckdb", "pandas", "openai"}
    for path in CORE_ROOT.rglob("*.py"):
        assert _imported_roots(path).isdisjoint(forbidden)


def test_api_does_not_import_streamlit() -> None:
    for path in API_ROOT.rglob("*.py"):
        assert "streamlit" not in _imported_roots(path)


def test_frontend_does_not_import_fastapi() -> None:
    assert "fastapi" not in _imported_roots(FRONTEND)
