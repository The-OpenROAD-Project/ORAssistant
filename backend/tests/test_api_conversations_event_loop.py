"""The JSON answer of POST /conversations/agent-retriever runs the graph off
the event loop, so the server answers other requests meanwhile. The questions
of one conversation still run one at a time."""

import asyncio
import threading
from collections.abc import Callable, Iterator
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.database import crud
from src.database.models import Base

with patch("src.agents.retriever_graph.RetrieverGraph", return_value=MagicMock()):
    from src.api.routers import conversations


def answer_updates(answer: str) -> list[dict]:
    """stream_mode="updates" output of one RAG run."""
    return [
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
        {"rag_generate": {"messages": [answer]}},
    ]


def serve_graph(run_graph: Callable[..., Iterator[dict]]) -> None:
    """Make the endpoint call run_graph for each graph run."""
    graph = MagicMock()
    graph.graph.stream.side_effect = run_graph
    conversations._rg = graph
    conversations._rg_started.set()
    conversations._rg_ready.set()


@pytest.fixture
def app():
    conversations.reset_graph_state_for_testing()
    app = FastAPI()
    app.include_router(conversations.router)
    # No database: the endpoint keeps history in memory.
    app.dependency_overrides[conversations.get_optional_db] = lambda: None
    yield app
    conversations.reset_graph_state_for_testing()


@pytest.fixture
def session_factory(app):
    """Store the history in one in-memory database, shared by the requests."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    # An async dependency opens and closes each session on the event loop
    # thread, which runs the endpoint's queries too. Overlapping requests
    # then never use the shared connection at the same time.
    async def test_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[conversations.get_optional_db] = test_db
    yield session_factory
    engine.dispose()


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
        return iter(answer_updates("OpenROAD is a tool."))

    serve_graph(run_graph)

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


async def test_overlapping_questions_in_one_conversation_run_in_turn(
    app, session_factory
):
    first_run_started = threading.Event()
    second_run_started = threading.Event()
    second_run_overlapped = []
    histories = []

    def run_graph(inputs, **kwargs):
        question = inputs["messages"][0][1]
        histories.append(inputs["chat_history"])
        if question == "What is OpenROAD?":
            first_run_started.set()
            # Hold the first run while the second question arrives. The
            # second run waits for this one to end, so the wait times out.
            second_run_overlapped.append(second_run_started.wait(timeout=1))
        else:
            second_run_started.set()
        return iter(answer_updates(f"Answer to {question}"))

    serve_graph(run_graph)
    conversation_uuid = uuid4()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

        def ask(question):
            return client.post(
                "/conversations/agent-retriever",
                json={"query": question, "conversation_uuid": str(conversation_uuid)},
            )

        first = asyncio.create_task(ask("What is OpenROAD?"))
        assert await asyncio.to_thread(first_run_started.wait, 5)
        second = asyncio.create_task(ask("What is CTS?"))
        responses = await asyncio.gather(first, second)

    assert [response.json()["response"] for response in responses] == [
        "Answer to What is OpenROAD?",
        "Answer to What is CTS?",
    ]
    assert second_run_overlapped == [False]
    # The second run sees the first question and its answer.
    assert histories == [
        "",
        "User : What is OpenROAD?\nAI : Answer to What is OpenROAD?\n\n",
    ]
    with session_factory() as db:
        assert crud.get_conversation_history(db, conversation_uuid) == [
            {"User": "What is OpenROAD?", "AI": "Answer to What is OpenROAD?"},
            {"User": "What is CTS?", "AI": "Answer to What is CTS?"},
        ]
    # The last question of the conversation removes its lock.
    assert conversations._conversation_locks == {}
