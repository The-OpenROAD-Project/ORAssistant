from operator import add
from typing import TypedDict, Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    context: Annotated[list[AnyMessage], add_messages]
    context_list: Annotated[list[str], add]
    tools: list[str]
    sources: Annotated[list[str], add]
    urls: Annotated[list[str], add]
    chat_history: str
    agent_type: list[str]
    mcp_response: Annotated[list[AnyMessage], add_messages]
