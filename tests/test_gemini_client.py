
from types import SimpleNamespace

import httpx
import pytest

from src.generation import gemini_client


def test_generate_text_success(monkeypatch):
    class FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="Test response")

    fake_client = SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(
        gemini_client,
        "get_gemini_client",
        lambda: fake_client,
    )

    result = gemini_client.generate_text("Test prompt")

    assert result == "Test response"


def test_generate_text_retries_on_connection_error(monkeypatch):
    class FakeModels:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1

            if self.calls == 1:
                raise httpx.RemoteProtocolError("Connection interrupted")

            return SimpleNamespace(text="Recovered response")

    fake_models = FakeModels()
    fake_client = SimpleNamespace(models=fake_models)

    monkeypatch.setattr(
        gemini_client,
        "get_gemini_client",
        lambda: fake_client,
    )
    monkeypatch.setattr(gemini_client.time, "sleep", lambda seconds: None)

    result = gemini_client.generate_text("Test prompt")

    assert result == "Recovered response"
    assert fake_models.calls == 2


def test_generate_text_fails_after_max_retries(monkeypatch):
    class FakeModels:
        def generate_content(self, **kwargs):
            raise httpx.RemoteProtocolError("Connection interrupted")

    fake_client = SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(
        gemini_client,
        "get_gemini_client",
        lambda: fake_client,
    )
    monkeypatch.setattr(gemini_client.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        gemini_client.generate_text("Test prompt")


def test_generate_text_rejects_empty_prompt():
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        gemini_client.generate_text("   ")
