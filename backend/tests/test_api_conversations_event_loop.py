"""The JSON answer of POST /conversations/agent-retriever runs the graph off
the event loop, so the server answers other requests meanwhile."""

import asyncio
import threading
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI

with patch("src.agents.retriever_graph.RetrieverGraph", return_value=MagicMock()):
    from src.api.routers import conversations


# stream_mode="updates" output of one RAG run.
ANSWER_UPDATES = [
    {"classify": {"agent_type": ["rag_agent"]}},
    {"rag_agent": {"tools": ["retrieve_general"]}},
    {
        "retrieve_general": {
            "context": "ctx",
            "sources": [],
            "urls": ["https://example.com/doc"],
            "context_list": ["ctx"],
        }
    },
    {"rag_generate": {"messages": ["OpenROAD is a tool."]}},
]


@pytest.fixture
def app():
    conversations.reset_graph_state_for_testing()
    app = FastAPI()
    app.include_router(conversations.router)
    # No database: the endpoint keeps history in memory.
    app.dependency_overrides[conversations.get_optional_db] = lambda: None
    yield app
    conversations.reset_graph_state_for_testing()


async def test_the_ready_probe_answers_while_a_json_answer_runs(app):
    run_started = threading.Event()
    probe_answered = threading.Event()
    held_until_probe_answered = []

    def run_graph(*args, **kwargs):
        run_started.set()
        # Hold the run, as retrieval and the LLM calls do, until the probe
        # has its answer. A run on the event loop blocks the probe, so the
        # wait times out.
        held_until_probe_answered.append(probe_answered.wait(timeout=5))
        return iter(ANSWER_UPDATES)

    graph = MagicMock()
    graph.graph.stream.side_effect = run_graph
    conversations._rg = graph
    conversations._rg_started.set()
    conversations._rg_ready.set()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        answer = asyncio.create_task(
            client.post(
                "/conversations/agent-retriever", json={"query": "What is OpenROAD?"}
            )
        )
        assert await asyncio.to_thread(run_started.wait, 5)
        probe = await client.get("/conversations/ready")
        probe_answered.set()
        response = await answer

    assert probe.json() == {"status": "ready"}
    assert held_until_probe_answered == [True]
    assert response.status_code == 200
    assert response.json()["response"] == "OpenROAD is a tool."
