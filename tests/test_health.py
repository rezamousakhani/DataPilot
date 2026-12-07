"""The API reports health without requiring credentials."""

from fastapi.testclient import TestClient

from datapilot.api.app import create_app
from datapilot.core.errors import ConfigurationError
from datapilot.core.settings import Settings


def test_health_endpoint() -> None:
    app = create_app(Settings(_env_file=None))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "datapilot"}


def test_application_error_hides_traceback() -> None:
    app = create_app(Settings(_env_file=None))

    @app.get("/_test/fail")
    def fail() -> None:
        raise ConfigurationError("Settings could not be loaded.")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/_test/fail")

    assert response.status_code == 400
    assert response.json() == {
        "error": "configuration_error",
        "message": "Settings could not be loaded.",
    }
    assert "Traceback" not in response.text
