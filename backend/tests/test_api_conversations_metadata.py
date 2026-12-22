"""HTTP tests for the title and order of the conversation list.

The Next.js app creates a conversation with POST /conversations, then sends
each question with its conversation_uuid.
"""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.database import get_db
from src.database.models import Base

with patch("src.agents.retriever_graph.RetrieverGraph", return_value=MagicMock()):
    from src.api.routers import conversations


async def answer_events(*args, **kwargs):
    """astream_events of one RAG run: the classifier call, then the answer."""
    yield {"event": "on_chat_model_end", "data": {}}
    yield {
        "event": "on_chat_model_stream",
        "data": {"chunk": AIMessageChunk(content="OpenROAD is a tool.")},
    }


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
def client():
    # One in-memory database, shared by the request threads.
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    def test_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    graph = MagicMock()
    graph.graph.astream_events = answer_events
    graph.graph.stream.side_effect = lambda *args, **kwargs: iter(ANSWER_UPDATES)
    conversations._rg = graph
    conversations._rg_started.set()
    conversations._rg_ready.set()

    app = FastAPI()
    app.include_router(conversations.router)
    app.dependency_overrides[get_db] = test_db
    yield TestClient(app)
    conversations.reset_graph_state_for_testing()
    engine.dispose()


@pytest.mark.parametrize(
    "path", ["/conversations/agent-retriever", "/conversations/agent-retriever/stream"]
)
def test_first_question_titles_the_conversation_and_moves_it_to_the_top(client, path):
    first = client.post("/conversations").json()
    second = client.post("/conversations").json()
    assert first["title"] is None

    response = client.post(
        path,
        json={"query": "What is OpenROAD?", "conversation_uuid": first["uuid"]},
    )
    assert response.status_code == 200

    listed = client.get("/conversations").json()
    assert [c["uuid"] for c in listed] == [first["uuid"], second["uuid"]]
    assert listed[0]["title"] == "What is OpenROAD?"
    updated_at = datetime.fromisoformat(listed[0]["updated_at"])
    assert updated_at > datetime.fromisoformat(first["updated_at"])
    assert listed[1]["title"] is None
