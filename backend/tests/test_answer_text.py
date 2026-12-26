"""Tests that users get the text of an answer, not a LangChain message object."""

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph

import chatbot
from src.agents.retriever_typing import AgentState
from src.api.routers.conversations import parse_agent_output

ANSWER = "Use `global_placement`."


@pytest.mark.parametrize("parse", [parse_agent_output, chatbot.parse_output])
@pytest.mark.parametrize(
    "generated",
    [
        ANSWER,
        AIMessage(content=ANSWER),
        AIMessage(content=[{"type": "text", "text": ANSWER}]),
    ],
    ids=["text", "message", "content blocks"],
)
def test_answer_is_plain_text(parse, generated):
    # The add_messages reducer turns the text from the LLM chain into a message,
    # so run the same state through a graph instead of building the output here.
    graph = StateGraph(AgentState)
    graph.add_sequence(
        [
            ("classify", lambda state: {"agent_type": ["rag_agent"]}),
            ("rag_agent", lambda state: {"tools": []}),
            ("rag_generate", lambda state: {"messages": [generated]}),
        ]
    )
    graph.set_entry_point("classify")
    inputs = {"messages": [("user", "query")], "chat_history": ""}
    output = list(graph.compile().stream(inputs, stream_mode="updates"))

    response, _, _ = parse(output)

    assert response == ANSWER
