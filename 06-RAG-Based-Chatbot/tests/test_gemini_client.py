
import pytest

from src.gemini_client import GeminiClient


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, response):
        self.response = response
        self.last_model = None
        self.last_contents = None

    def generate_content(self, model, contents):
        self.last_model = model
        self.last_contents = contents
        return self.response


class FakeClient:
    def __init__(self, response):
        self.models = FakeModels(response)


def test_generate_content_success():
    client = GeminiClient(
        api_key="test-key",
        model_name="test-model",
    )

    fake_client = FakeClient(
        FakeResponse("Gemini response")
    )
    client.client = fake_client

    result = client.generate_content("Explain RAG.")

    assert result == "Gemini response"
    assert fake_client.models.last_model == "test-model"
    assert fake_client.models.last_contents == "Explain RAG."


def test_empty_prompt():
    client = GeminiClient(api_key="test-key")

    with pytest.raises(ValueError):
        client.generate_content("")


def test_invalid_prompt_type():
    client = GeminiClient(api_key="test-key")

    with pytest.raises(TypeError):
        client.generate_content(123)


def test_empty_gemini_response():
    client = GeminiClient(api_key="test-key")
    client.client = FakeClient(FakeResponse(""))

    with pytest.raises(RuntimeError):
        client.generate_content("Explain RAG.")


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Prevent load_dotenv from loading the actual .env file.
    monkeypatch.setattr(
        "src.gemini_client.load_dotenv",
        lambda: None,
    )

    with pytest.raises(ValueError):
        GeminiClient(api_key=None)
