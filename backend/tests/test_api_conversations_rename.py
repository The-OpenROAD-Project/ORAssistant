"""HTTP tests for PATCH /conversations/{id}, which renames a conversation."""

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.database import get_db
from src.database.models import Base

with patch("src.agents.retriever_graph.RetrieverGraph", return_value=MagicMock()):
    from src.api.routers import conversations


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

    app = FastAPI()
    app.include_router(conversations.router)
    app.dependency_overrides[get_db] = test_db
    yield TestClient(app)
    engine.dispose()


@pytest.fixture
def conversation(client):
    return client.post("/conversations").json()


def test_rename_returns_the_conversation_with_its_new_title(client, conversation):
    response = client.patch(
        f"/conversations/{conversation['uuid']}", json={"title": "Placement"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["uuid"] == conversation["uuid"]
    assert body["title"] == "Placement"
    assert body["created_at"] == conversation["created_at"]
    assert "messages" not in body
    stored = client.get(f"/conversations/{conversation['uuid']}").json()
    assert stored["title"] == "Placement"


def test_rename_strips_surrounding_whitespace(client, conversation):
    response = client.patch(
        f"/conversations/{conversation['uuid']}", json={"title": "  Placement \n"}
    )

    assert response.status_code == 200
    assert response.json()["title"] == "Placement"


def test_rename_accepts_a_title_that_fills_the_column(client, conversation):
    response = client.patch(
        f"/conversations/{conversation['uuid']}", json={"title": "A" * 500}
    )

    assert response.status_code == 200
    assert response.json()["title"] == "A" * 500


@pytest.mark.parametrize(
    "body",
    [{}, {"title": None}, {"title": ""}, {"title": "   "}, {"title": "A" * 501}],
    ids=["missing", "null", "empty", "blank", "too-long"],
)
def test_rename_rejects_an_invalid_title(client, conversation, body):
    response = client.patch(f"/conversations/{conversation['uuid']}", json=body)

    assert response.status_code == 422
    stored = client.get(f"/conversations/{conversation['uuid']}").json()
    assert stored["title"] is None


def test_rename_of_an_unknown_conversation_is_404(client):
    response = client.patch(f"/conversations/{uuid4()}", json={"title": "Placement"})

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found"}


def test_rename_with_the_database_disabled_is_503(client):
    with patch.object(conversations, "use_db", False):
        response = client.patch(
            f"/conversations/{uuid4()}", json={"title": "Placement"}
        )

    assert response.status_code == 503
    assert response.json() == {"detail": conversations.DB_DISABLED_MSG}


def test_rename_reports_a_database_error_as_500(client, conversation):
    with patch.object(
        conversations.crud,
        "update_conversation_title",
        side_effect=SQLAlchemyError("DB error"),
    ):
        response = client.patch(
            f"/conversations/{conversation['uuid']}", json={"title": "Placement"}
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to rename conversation"}


def test_the_nextjs_origin_may_send_patch():
    from src.api.main import app

    # The browser asks first, because the Next.js app and the API have
    # different origins.
    response = TestClient(app).options(
        f"/conversations/{uuid4()}",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "PATCH",
        },
    )

    assert response.status_code == 200
    assert "PATCH" in response.headers["access-control-allow-methods"]
