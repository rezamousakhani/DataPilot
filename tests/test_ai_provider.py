"""Provider-independent interface contract."""

import dataclasses
import subprocess
import sys

import pytest

from datapilot.ai.provider import ChatProvider, ProviderResult


def test_provider_result_accepts_valid_content() -> None:
    result = ProviderResult(content="verified answer", model="gpt-test")

    assert result.content == "verified answer"
    assert result.model == "gpt-test"


def test_provider_result_model_is_optional() -> None:
    assert ProviderResult(content="answer").model is None


@pytest.mark.parametrize("content", ["", "   ", "\n\t ", "\u00a0"])
def test_provider_result_rejects_blank_content(content: str) -> None:
    with pytest.raises(ValueError):
        ProviderResult(content=content)


def test_provider_result_rejects_blank_model() -> None:
    with pytest.raises(ValueError):
        ProviderResult(content="answer", model="   ")


def test_provider_result_is_frozen() -> None:
    result = ProviderResult(content="answer")

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.content = "other"  # type: ignore[misc]


def test_fake_provider_satisfies_the_protocol() -> None:
    class FakeProvider:
        def complete(
            self,
            *,
            system: str,
            user: str,
            max_output_tokens: int,
        ) -> ProviderResult:
            return ProviderResult(content="ok")

    assert isinstance(FakeProvider(), ChatProvider)


def test_object_without_complete_does_not_satisfy_the_protocol() -> None:
    class NotAProvider:
        def unrelated(self) -> None:
            return None

    assert not isinstance(NotAProvider(), ChatProvider)


@pytest.mark.parametrize("module", ["datapilot.ai", "datapilot.ai.provider"])
def test_importing_the_abstraction_does_not_load_httpx(module: str) -> None:
    """Run in a subprocess so already-imported httpx cannot mask the result."""

    code = f"import sys; import {module}; print('httpx' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "False"
