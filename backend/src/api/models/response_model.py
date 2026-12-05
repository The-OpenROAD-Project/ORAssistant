from typing import Annotated, Optional
from pydantic import BaseModel, ConfigDict, StringConstraints
from datetime import datetime
from uuid import UUID


class UserInput(BaseModel):
    query: str
    list_sources: bool = False
    list_context: bool = False
    # Used only by POST /conversations/agent-retriever: true selects an event
    # stream. POST /conversations/agent-retriever/stream always streams.
    stream: bool = False
    conversation_uuid: Optional[UUID] = None


class ContextSource(BaseModel):
    source: str = ""
    context: str = ""


class SuggestedQuestions(BaseModel):
    suggested_questions: list[str]


class SuggestedQuestionInput(BaseModel):
    latest_question: str
    assistant_answer: str


class ChatResponse(BaseModel):
    response: str
    context_sources: list[ContextSource] = []
    tools: list[str] = []


class MessageResponse(BaseModel):
    uuid: UUID
    conversation_uuid: UUID
    role: str
    content: str
    context_sources: Optional[dict] = None
    tools: Optional[list] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationResponse(BaseModel):
    uuid: UUID
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    messages: list[MessageResponse] = []

    model_config = ConfigDict(from_attributes=True)


class ConversationUpdateInput(BaseModel):
    # The title column holds 500 characters. Surrounding whitespace is dropped.
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]


class ConversationListResponse(BaseModel):
    uuid: UUID
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
