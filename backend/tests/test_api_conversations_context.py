"""Unit tests for context sources parsed from the agent graph output."""

from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph

from src.agents.retriever_rag import ToolNode
from src.agents.retriever_typing import AgentState
from src.api.routers.conversations import parse_agent_output
from src.tools.format_docs import format_docs


def rag_graph_output(docs: list[Document]) -> list[dict]:
    """Stream retrieval through the same state reducers as the API."""
    retriever_tool = Mock()
    retriever_tool.invoke.return_value = format_docs(docs)
    graph = StateGraph(AgentState)
    graph.add_sequence(
        [
            ("classify", lambda state: {"agent_type": ["rag_agent"]}),
            ("rag_agent", lambda state: {"tools": ["retrieve_general"]}),
            ("retrieve_general", ToolNode(retriever_tool).get_node),
            ("rag_generate", lambda state: {"messages": [AIMessage(content="answer")]}),
        ]
    )
    graph.set_entry_point("classify")
    inputs = {"messages": [("user", "query")], "chat_history": ""}
    return list(graph.compile().stream(inputs, stream_mode="updates"))


class TestRagContextSources:
    """Test suite for RAG context sources in parse_agent_output."""

    def test_each_source_holds_its_own_chunk(self):
        """Each context source pairs one chunk's text with that chunk's URL."""
        docs = [
            Document(
                page_content="Chunk about placement.",
                metadata={"source": "place.md", "url": "https://example.com/place"},
            ),
            Document(
                page_content="Chunk about routing.",
                metadata={"source": "route.md", "url": "https://example.com/route"},
            ),
        ]

        output = rag_graph_output([*docs, docs[0]])
        _, context_sources, _ = parse_agent_output(output)

        assert [(cs.source, cs.context) for cs in context_sources] == [
            ("https://example.com/place", "Chunk about placement."),
            ("https://example.com/route", "Chunk about routing."),
            ("https://example.com/place", "Chunk about placement."),
        ]
        assert output[2]["retrieve_general"]["sources"] == [
            "place.md",
            "route.md",
            "place.md",
        ]
