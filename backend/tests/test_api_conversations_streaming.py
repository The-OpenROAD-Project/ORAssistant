"""Unit tests for streaming conversation endpoint."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from uuid import uuid4
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableLambda

from src.database.models import Base
from src.database import crud
from src.api.models.response_model import UserInput

# Patch RetrieverGraph globally before any other imports
mock_rg_instance = MagicMock()
mock_graph_global = MagicMock()
mock_rg_instance.graph = mock_graph_global

with patch("src.agents.retriever_graph.RetrieverGraph", return_value=mock_rg_instance):
    from src.api.routers import conversations  # noqa: F401


@pytest.fixture
def db_session():
    """Create an in-memory SQLite database for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def mock_retriever_graph():
    """Mock RetrieverGraph for streaming tests."""
    mock_graph_global.reset_mock()
    conversations._rg = mock_rg_instance
    conversations._rg_started.set()
    conversations._rg_ready.set()
    yield mock_graph_global
    conversations.reset_graph_state_for_testing()


@pytest.fixture
def sample_user_input():
    """Sample user input for testing."""
    return UserInput(
        query="What is OpenROAD?",
        list_sources=False,
        list_context=False,
        conversation_uuid=uuid4(),
    )


class TestStreamingEndpoint:
    """Test suite for the streaming endpoint."""

    @pytest.mark.asyncio
    async def test_get_response_stream_basic(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test basic streaming response generation."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {
                "event": "on_retriever_end",
                "data": {
                    "output": [
                        Mock(metadata={"url": "https://example.com/doc1"}),
                        Mock(metadata={"url": "https://example.com/doc2"}),
                    ]
                },
            }
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="OpenROAD ")},
            }
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="is a ")},
            }
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="tool.")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        assert len(chunks) > 0
        assert any("OpenROAD " in chunk for chunk in chunks)
        assert any("is a " in chunk for chunk in chunks)
        assert any("tool." in chunk for chunk in chunks)
        assert any("Sources:" in chunk for chunk in chunks)
        assert any("example.com/doc1" in chunk for chunk in chunks)

        all_conversations = crud.get_all_conversations(db_session)
        assert len(all_conversations) == 1
        conversation = all_conversations[0]
        assert conversation.uuid == sample_user_input.conversation_uuid

        messages = conversation.messages
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[0].content == "What is OpenROAD?"
        assert messages[1].role == "assistant"
        assert "OpenROAD is a tool." in messages[1].content

    @pytest.mark.asyncio
    async def test_get_response_stream_reads_content_blocks(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Gemini 3 chunks carry a list of blocks, and a block without text is skipped."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            for block in (
                {"type": "text", "text": "OpenROAD is "},
                {"type": "thinking", "thinking": "hidden"},
                {"type": "text", "text": "a tool.", "extras": {"signature": "c2ln"}},
            ):
                yield {
                    "event": "on_chat_model_stream",
                    "data": {"chunk": AIMessageChunk(content=[block])},
                }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = [c async for c in get_response_stream(sample_user_input, db_session)]

        assert chunks[:-1] == ["OpenROAD is \n\n", "a tool.\n\n"]
        (conversation,) = crud.get_all_conversations(db_session)
        assert conversation.messages[1].content == "OpenROAD is a tool."

    @pytest.mark.asyncio
    async def test_get_response_stream_creates_conversation(
        self, db_session: Session, mock_retriever_graph
    ):
        """Test that streaming creates a new conversation if UUID is None."""
        from src.api.routers.conversations import get_response_stream

        user_input = UserInput(
            query="Test question", list_sources=False, conversation_uuid=None
        )

        async def mock_astream_events(*args, **kwargs):
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Test response")},
            }
            yield {"event": "on_chat_model_end", "data": {}}
            yield {"event": "on_chat_model_end", "data": {}}

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(user_input, db_session):
            chunks.append(chunk)

        all_conversations = crud.get_all_conversations(db_session)
        assert len(all_conversations) == 1

    @pytest.mark.asyncio
    async def test_get_response_stream_with_chat_history(
        self, db_session: Session, mock_retriever_graph
    ):
        """Test streaming with existing chat history."""
        from src.api.routers.conversations import get_response_stream

        conv_uuid = uuid4()
        _conv = crud.create_conversation(
            db_session, conversation_uuid=conv_uuid, title="Test"
        )
        crud.create_message(
            db_session,
            conversation_uuid=conv_uuid,
            role="user",
            content="Previous question",
        )
        crud.create_message(
            db_session,
            conversation_uuid=conv_uuid,
            role="assistant",
            content="Previous answer",
        )

        user_input = UserInput(query="Follow-up question", conversation_uuid=conv_uuid)

        captured_inputs = []

        async def mock_astream_events(inputs, *args, **kwargs):
            captured_inputs.append(inputs)
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Follow-up answer")},
            }
            yield {"event": "on_chat_model_end", "data": {}}
            yield {"event": "on_chat_model_end", "data": {}}

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(user_input, db_session):
            chunks.append(chunk)

        assert len(captured_inputs) == 1
        assert "chat_history" in captured_inputs[0]
        chat_history = captured_inputs[0]["chat_history"]
        assert "Previous question" in chat_history
        assert "Previous answer" in chat_history

    @pytest.mark.asyncio
    async def test_get_response_stream_multiple_retrievals(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test streaming with multiple retrieval events."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {
                "event": "on_retriever_start",
                "data": {
                    "output": [Mock(metadata={"url": "https://example.com/doc1"})]
                },
            }
            yield {
                "event": "on_retriever_end",
                "data": {
                    "output": [
                        Mock(metadata={"url": "https://example.com/doc2"}),
                        Mock(metadata={"url": "https://example.com/doc3"}),
                    ]
                },
            }
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Response")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        sources_chunk = [c for c in chunks if "Sources:" in c][0]
        assert "doc1" in sources_chunk
        assert "doc2" in sources_chunk
        assert "doc3" in sources_chunk

    @pytest.mark.asyncio
    async def test_get_response_stream_lists_only_reranked_sources(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test that documents dropped by the reranker are not listed as sources."""
        from src.api.routers.conversations import get_response_stream

        docs = [
            Document(page_content=f"OpenROAD {name}", metadata={"url": name})
            for name in ("kept", "dropped1", "dropped2")
        ]

        class KeepFirst(BaseDocumentCompressor):
            def compress_documents(self, documents, query, callbacks=None):
                return [doc for doc in documents if doc.metadata["url"] == "kept"]

        bm25 = BM25Retriever.from_documents(docs)
        retriever = ContextualCompressionRetriever(
            base_compressor=KeepFirst(),
            base_retriever=EnsembleRetriever(retrievers=[bm25, bm25]),
        )
        graph = RunnableLambda(lambda inputs: retriever.invoke("OpenROAD"))
        mock_retriever_graph.astream_events = graph.astream_events

        chunks = [c async for c in get_response_stream(sample_user_input, db_session)]

        assert chunks[-1] == "Sources: kept\n\n"

    @pytest.mark.asyncio
    async def test_get_response_stream_filters_duplicate_urls(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test that duplicate URLs are filtered out."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {
                "event": "on_retriever_end",
                "data": {
                    "output": [
                        Mock(metadata={"url": "https://example.com/doc1"}),
                        Mock(metadata={"url": "https://example.com/doc1"}),
                        Mock(metadata={"url": "https://example.com/doc2"}),
                    ]
                },
            }
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Test")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        sources_chunk = [c for c in chunks if "Sources:" in c][0]
        doc1_count = sources_chunk.count("doc1")
        assert doc1_count == 1

    @pytest.mark.asyncio
    async def test_get_response_stream_skips_first_llm_call(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test that streaming only outputs from second LLM call onwards."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="SHOULD_NOT_APPEAR")},
            }
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="SHOULD_APPEAR")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        content_chunks = [c for c in chunks if "Sources:" not in c]
        assert not any("SHOULD_NOT_APPEAR" in c for c in content_chunks)
        assert any("SHOULD_APPEAR" in c for c in content_chunks)

    @pytest.mark.asyncio
    async def test_get_response_stream_handles_non_ai_message_chunks(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test handling of non-AIMessageChunk content."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": "plain_string"},
            }
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Valid content")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        content_chunks = [c for c in chunks if "Sources:" not in c]
        assert any("Valid content" in c for c in content_chunks)

    @pytest.mark.asyncio
    async def test_get_response_stream_saves_context_sources(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test that context sources are saved to database."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {
                "event": "on_retriever_end",
                "data": {
                    "output": [
                        Mock(metadata={"url": "https://example.com/doc1"}),
                        Mock(metadata={"url": "https://example.com/doc2"}),
                    ]
                },
            }
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Response")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        all_conversations = crud.get_all_conversations(db_session)
        conversation = all_conversations[0]
        assistant_message = [m for m in conversation.messages if m.role == "assistant"][
            0
        ]

        assert assistant_message.context_sources is not None
        assert "sources" in assistant_message.context_sources
        sources = assistant_message.context_sources["sources"]
        assert len(sources) == 2
        assert any(s["source"] == "https://example.com/doc1" for s in sources)
        assert any(s["source"] == "https://example.com/doc2" for s in sources)

    @pytest.mark.asyncio
    async def test_get_response_stream_title_truncation(
        self, db_session: Session, mock_retriever_graph
    ):
        """Test that conversation title is truncated to 100 characters."""
        from src.api.routers.conversations import get_response_stream

        long_query = "A" * 150
        user_input = UserInput(query=long_query, conversation_uuid=None)

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Response")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(user_input, db_session):
            chunks.append(chunk)

        all_conversations = crud.get_all_conversations(db_session)
        conversation = all_conversations[0]
        assert len(conversation.title) == 100

    @pytest.mark.asyncio
    async def test_get_agent_response_streaming_endpoint(
        self, db_session: Session, mock_retriever_graph
    ):
        """Test the FastAPI streaming endpoint wrapper."""
        from src.api.routers.conversations import get_agent_response_streaming
        from starlette.responses import StreamingResponse

        user_input = UserInput(query="Test", conversation_uuid=uuid4())

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Test response")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        response = await get_agent_response_streaming(user_input, db_session)

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"

    @pytest.mark.asyncio
    async def test_get_response_stream_graph_not_initialized(
        self, db_session: Session, sample_user_input: UserInput
    ):
        """Test behavior when graph is not initialized."""
        from src.api.routers.conversations import get_response_stream

        conversations.reset_graph_state_for_testing()

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        assert any("still initializing" in c for c in chunks)

    @pytest.mark.asyncio
    async def test_get_response_stream_empty_content(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test handling of empty message content."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="")},
            }
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Valid")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        content_chunks = [c for c in chunks if "Sources:" not in c and c.strip()]
        assert all("Valid" in c for c in content_chunks if c.strip())

    @pytest.mark.asyncio
    async def test_get_response_stream_no_sources(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Test streaming when no retrieval sources are found."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Response without sources")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        assert any("Sources:" in c for c in chunks)
        sources_chunk = [c for c in chunks if "Sources:" in c][0]
        assert sources_chunk.strip() == "Sources:"

    @pytest.mark.asyncio
    async def test_get_response_stream_never_yields_none(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        """Regression: non-AIMessageChunk events must not leak "None" into the client stream (issue #243, bug 2)."""
        from src.api.routers.conversations import get_response_stream

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": "plain_string"},
            }
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Valid content")},
            }

        mock_retriever_graph.astream_events = mock_astream_events

        chunks = []
        async for chunk in get_response_stream(sample_user_input, db_session):
            chunks.append(chunk)

        assert not any(c.strip() == "None" for c in chunks)


class TestInMemoryChatHistoryBounding:
    """Regression tests: in-memory chat_history must be bounded when USE_DB is false (issue #243, bug 4)."""

    @pytest.fixture(autouse=True)
    def _clean_chat_history(self):
        conversations.chat_history.clear()
        yield
        conversations.chat_history.clear()

    def test_add_conversation_evicts_oldest_when_over_capacity(self):
        with patch.object(conversations, "MAX_IN_MEMORY_CONVERSATIONS", 3):
            uuids = [uuid4() for _ in range(5)]
            for u in uuids:
                conversations.add_conversation_to_history(u)

            assert len(conversations.chat_history) == 3
            assert uuids[0] not in conversations.chat_history
            assert uuids[1] not in conversations.chat_history
            assert uuids[2] in conversations.chat_history
            assert uuids[3] in conversations.chat_history
            assert uuids[4] in conversations.chat_history

    def test_add_conversation_stays_bounded_over_many_inserts(self):
        with patch.object(conversations, "MAX_IN_MEMORY_CONVERSATIONS", 10):
            for _ in range(1000):
                conversations.add_conversation_to_history(uuid4())

            assert len(conversations.chat_history) == 10


class TestDatabaseFailures:
    """The chat endpoints keep working when the database fails."""

    def test_history_read_failure_rolls_back(self):
        from sqlalchemy.exc import SQLAlchemyError

        db = Mock(spec=Session)
        with patch.object(
            conversations.crud,
            "get_conversation_history",
            side_effect=SQLAlchemyError("DB error"),
        ):
            history = conversations.get_history_str(db, uuid4())

        assert history == ""
        db.rollback.assert_called_once()

    @pytest.mark.asyncio
    async def test_stream_keeps_history_in_memory_when_the_db_fails(
        self, db_session: Session, mock_retriever_graph, sample_user_input: UserInput
    ):
        from sqlalchemy.exc import SQLAlchemyError

        async def mock_astream_events(*args, **kwargs):
            yield {"event": "on_chat_model_end", "data": {}}
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": AIMessageChunk(content="Answer")},
            }

        mock_retriever_graph.astream_events = mock_astream_events
        conversation_uuid = sample_user_input.conversation_uuid

        with patch.object(
            conversations.crud,
            "create_message",
            side_effect=SQLAlchemyError("DB error"),
        ):
            chunks = [
                chunk
                async for chunk in conversations.get_response_stream(
                    sample_user_input, db_session
                )
            ]

        assert any("Answer" in chunk for chunk in chunks)
        assert conversations.chat_history[conversation_uuid] == [
            {"User": "What is OpenROAD?", "AI": "Answer"}
        ]
