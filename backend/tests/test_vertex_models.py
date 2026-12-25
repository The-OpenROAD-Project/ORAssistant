import json
import socket
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from google.oauth2.credentials import Credentials

from chatbot import setup_llm
from src.tools.vertex_models import vertex_model_kwargs
from src.vectorstores.faiss import create_embedding_model

VERTEX_PREFIX = "/v1beta1/projects/adc-project/locations"


def test_gemini_3_uses_the_global_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west4")

    assert vertex_model_kwargs("gemini-3.6-flash") == {
        "model": "gemini-3.6-flash",
        "vertexai": True,
        "location": "global",
    }


@pytest.mark.parametrize("model_name", ["gemini-2.5-flash", "gemini-2.5-pro"])
@pytest.mark.parametrize(
    ("configured", "expected"),
    [("europe-west4", "europe-west4"), ("", "us-central1"), (None, "us-central1")],
)
def test_older_models_use_the_configured_location(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    configured: str | None,
    expected: str,
) -> None:
    if configured is None:
        monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    else:
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", configured)

    assert vertex_model_kwargs(model_name) == {
        "model": model_name,
        "vertexai": True,
        "location": expected,
    }


@pytest.mark.parametrize("version", ["1.5_pro", "invalid"])
def test_unsupported_gemini_version(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    monkeypatch.setenv("LLM_MODEL", "gemini")
    monkeypatch.setenv("GOOGLE_GEMINI", version)

    with pytest.raises(ValueError, match=version):
        setup_llm()


class TestVertexRequests:
    """The requests reach Vertex AI with the service account."""

    @pytest.fixture(autouse=True)
    def google_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The SDK can also use httpx2. Keep the mock on httpx and fail
        # before connecting if a later version changes transports.
        monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx")
        monkeypatch.setattr(
            socket.socket,
            "connect",
            lambda *_: pytest.fail("Unexpected network connection"),
        )
        # backend/.env sets GOOGLE_API_KEY for the GOOGLE_GENAI embeddings.
        monkeypatch.setenv("GOOGLE_API_KEY", "must-not-be-sent")
        for name in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(
            "google.auth.default",
            lambda **_: (Credentials(token="adc-token"), "adc-project"),
        )

    @pytest.fixture
    def requests(self, monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
        sent: list[httpx.Request] = []

        def reply(_: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            sent.append(request)
            if request.url.path.endswith(":predict"):
                body: dict = {
                    "predictions": [{"embeddings": {"values": [len(sent), 1.0]}}]
                }
            elif request.url.path.endswith(":embedContent"):
                body = {"embedding": {"values": [len(sent), 1.0]}}
            else:
                parts = [{"text": "Run "}, {"text": "make."}]
                body = {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": parts},
                            "finishReason": "STOP",
                        }
                    ]
                }
            return httpx.Response(200, json=body)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
        return sent

    @pytest.mark.parametrize(
        ("model_name", "host", "location", "temperature"),
        [
            ("gemini-3.6-flash", "aiplatform.googleapis.com", "global", None),
            (
                "gemini-2.5-pro",
                "us-central1-aiplatform.googleapis.com",
                "us-central1",
                1.0,
            ),
            (
                "gemini-2.5-flash",
                "us-central1-aiplatform.googleapis.com",
                "us-central1",
                1.0,
            ),
        ],
    )
    def test_chat(
        self,
        requests: list[httpx.Request],
        monkeypatch: pytest.MonkeyPatch,
        model_name: str,
        host: str,
        location: str,
        temperature: float | None,
    ) -> None:
        monkeypatch.setenv("LLM_MODEL", "gemini")
        monkeypatch.setenv(
            "GOOGLE_GEMINI", model_name.removeprefix("gemini-").replace("-", "_")
        )
        monkeypatch.setenv("LLM_TEMP", "1.0")
        llm = setup_llm()

        assert llm.invoke("How do I build?").text == "Run make."

        (request,) = requests
        assert request.url.host == host
        assert request.url.path == (
            f"{VERTEX_PREFIX}/{location}/publishers/google/models/"
            f"{model_name}:generateContent"
        )
        assert request.headers["authorization"] == "Bearer adc-token"
        assert "x-goog-api-key" not in request.headers
        # Gemini 3.6 Flash uses fixed sampling, so omit the temperature.
        generation_config = json.loads(request.content).get("generationConfig", {})
        assert generation_config.get("temperature") == temperature

    @pytest.mark.parametrize(
        ("model_name", "size", "expected"),
        [
            ("publishers/google/models/gemini-embedding-001", 100, [1] * 6),
            ("gemini-embedding-2-preview", 100, [1] * 6),
            ("text-embedding-004", 100, [5, 1]),
            ("text-embedding-004", 3, [3, 3]),
        ],
    )
    async def test_vertex_batch_sizes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        model_name: str,
        size: int,
        expected: list[int],
    ) -> None:
        embeddings = create_embedding_model("GOOGLE_VERTEXAI", model_name)
        client = Mock()
        result = Mock(embeddings=[Mock(values=[0.1])])
        client.models.embed_content.return_value = result
        client.aio.models.embed_content = AsyncMock(return_value=result)
        monkeypatch.setattr(embeddings, "client", client)
        texts = [str(i) for i in range(6)]

        embeddings.embed_documents(texts, batch_size=size)
        await embeddings.aembed_documents(texts, batch_size=size)

        for api in (client.models, client.aio.models):
            calls = api.embed_content.call_args_list
            assert [len(call.kwargs["contents"]) for call in calls] == expected

    @pytest.mark.parametrize("size", [0, -1])
    async def test_invalid_batch_size(self, size: int) -> None:
        embeddings = create_embedding_model("GOOGLE_VERTEXAI", "text-embedding-004")
        # Empty input keeps the SDK from looping if zero reaches it.
        with pytest.raises(ValueError, match="batch_size must be positive"):
            embeddings.embed_documents([], batch_size=size)
        with pytest.raises(ValueError, match="batch_size must be positive"):
            await embeddings.aembed_documents([], batch_size=size)

    def test_embeddings(self, requests: list[httpx.Request]) -> None:
        embeddings = create_embedding_model("GOOGLE_VERTEXAI", "gemini-embedding-001")

        assert embeddings.embed_documents(["first", "second"]) == [
            [1.0, 1.0],
            [2.0, 1.0],
        ]
        assert embeddings.embed_query("question") == [3.0, 1.0]

        expected = [
            ("first", "RETRIEVAL_DOCUMENT"),
            ("second", "RETRIEVAL_DOCUMENT"),
            ("question", "RETRIEVAL_QUERY"),
        ]
        for request, (text, task) in zip(requests, expected, strict=True):
            path, method = request.url.path.rsplit(":", 1)
            assert path == (
                f"{VERTEX_PREFIX}/us-central1/publishers/google/models/"
                "gemini-embedding-001"
            )
            assert request.headers["authorization"] == "Bearer adc-token"
            assert "x-goog-api-key" not in request.headers
            payload = json.loads(request.content)
            # google-genai 3 uses embedContent for Gemini on Vertex AI.
            if method == "embedContent":
                assert payload["content"]["parts"] == [{"text": text}]
                assert payload["embedContentConfig"]["taskType"] == task
            else:
                assert method == "predict"
                assert payload["instances"] == [{"content": text, "task_type": task}]
