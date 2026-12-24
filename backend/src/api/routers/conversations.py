import os
import asyncio
import logging
import threading
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from typing import Any, AsyncGenerator, Optional
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessageChunk
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ...agents.retriever_graph import RetrieverGraph
from ...tools.vertex_models import vertex_model_kwargs
from ...database import get_db
from ...database import crud
from ..models.response_model import (
    ChatResponse,
    ContextSource,
    UserInput,
    ConversationResponse,
    ConversationListResponse,
    ConversationUpdateInput,
)

load_dotenv()
logging.basicConfig(level=os.environ.get("LOGLEVEL", "INFO").upper())

required_env_vars = [
    "USE_CUDA",
    "LLM_TEMP",
    "HF_EMBEDDINGS",
    "HF_RERANKER",
    "LLM_MODEL",
]

missing_vars = [var for var in required_env_vars if os.getenv(var) is None]
if missing_vars:
    raise ValueError(
        f"The following environment variables are not set: {', '.join(missing_vars)}"
    )

use_cuda: bool = False
llm_temp: float = 0.0
fast_mode: bool = False
debug: bool = False
enable_mcp: bool = False
use_db: bool = True

if str(os.getenv("USE_CUDA")).lower() in ("true"):
    use_cuda = True

if str(os.getenv("FAST_MODE")).lower() in ("true"):
    fast_mode = True

if str(os.getenv("DEBUG")).lower() in ("true"):
    debug = True

if str(os.getenv("ENABLE_MCP")).lower() in ("true"):
    enable_mcp = True

if str(os.getenv("USE_DB", "true")).lower() == "false":
    use_db = False

llm_temp_str = os.getenv("LLM_TEMP")
if llm_temp_str is not None:
    llm_temp = float(llm_temp_str)

embeddings_type: str = str(os.getenv("EMBEDDINGS_TYPE"))

if embeddings_type == "HF":
    embeddings_model_name = str(os.getenv("HF_EMBEDDINGS"))
elif embeddings_type == "GOOGLE_GENAI" or embeddings_type == "GOOGLE_VERTEXAI":
    embeddings_model_name = str(os.getenv("GOOGLE_EMBEDDINGS"))
else:
    raise ValueError(
        "EMBEDDINGS_TYPE environment variable must be set to 'HF', 'GOOGLE_GENAI', or 'GOOGLE_VERTEXAI'."
    )

embeddings_config = {"type": embeddings_type, "name": embeddings_model_name}

hf_reranker: str = str(os.getenv("HF_RERANKER"))

llm: ChatGoogleGenerativeAI | ChatOllama

if os.getenv("LLM_MODEL") == "ollama":
    model_name = str(os.getenv("OLLAMA_MODEL"))
    llm = ChatOllama(model=model_name, temperature=llm_temp)

elif os.getenv("LLM_MODEL") == "gemini":
    gemini_model = os.getenv("GOOGLE_GEMINI")
    if gemini_model in {"1_pro", "1.5_flash", "1.5_pro"}:
        raise ValueError(
            f"The selected Gemini model '{gemini_model}' (version 1.0–1.5) is disabled. "
            "Please upgrade to version 2.0 or higher (e.g., 3.6_flash, 2.5_pro)."
        )
    elif gemini_model == "3.6_flash":
        llm = ChatGoogleGenerativeAI(**vertex_model_kwargs("gemini-3.6-flash"))
    elif gemini_model == "2.5_flash":
        llm = ChatGoogleGenerativeAI(
            **vertex_model_kwargs("gemini-2.5-flash"), temperature=llm_temp
        )
    elif gemini_model == "2.5_pro":
        llm = ChatGoogleGenerativeAI(
            **vertex_model_kwargs("gemini-2.5-pro"), temperature=llm_temp
        )
    else:
        raise ValueError("GOOGLE_GEMINI environment variable not set to a valid value.")

else:
    raise ValueError("LLM_MODEL environment variable not set to a valid value.")

router = APIRouter(prefix="/conversations", tags=["conversations"])

DB_DISABLED_MSG = "Database is disabled. Conversation management unavailable."


def extract_rag_context_sources(output: list) -> list[ContextSource]:
    context_sources = []
    for element in output[1:-1]:
        if isinstance(element, dict):
            for key, value in element.items():
                if key.startswith("retrieve_") and isinstance(value, dict):
                    # "context" joins every chunk for the LLM prompt;
                    # "context_list" holds one text per chunk, in "urls" order.
                    urls = value.get("urls", [])
                    context_list = value.get("context_list", [])
                    for url, context in zip(urls, context_list):
                        context_sources.append(
                            ContextSource(context=context, source=url)
                        )
    return context_sources


def extract_mcp_context_sources(output: list) -> tuple[list[ContextSource], list[str]]:
    context_sources = []
    tools = []

    if "agent" in output[0] and "tools" in output[0]["agent"]:
        tools = output[0]["agent"]["tools"]
        for tool_index in range(len(tools)):
            tool_output = list(output[tool_index + 1].values())[0]
            urls = tool_output.get("urls", [])
            context_list = tool_output.get("context_list", [])
            for _url, _context in zip(urls, context_list):
                context_sources.append(ContextSource(context=_context, source=_url))

    return context_sources, tools


def validate_output_structure(output: Any) -> bool:
    return isinstance(output, list) and len(output) > 2 and isinstance(output[-1], dict)


def log_invalid_output(output: Any) -> None:
    logging.error(
        f"Invalid output structure: type={type(output)}, len={len(output) if isinstance(output, list) else 'N/A'}"
    )
    if isinstance(output, list) and len(output) > 0:
        logging.error(
            f"Last element keys: {output[-1].keys() if isinstance(output[-1], dict) else 'Not a dict'}"
        )


def get_agent_type(output: list) -> tuple[bool, str]:
    is_rag_agent = "rag_generate" in output[-1]
    generate_key = "rag_generate" if is_rag_agent else "generate"
    return is_rag_agent, generate_key


def extract_llm_response(output: list, generate_key: str) -> str | None:
    if generate_key not in output[-1]:
        logging.error(f"Missing {generate_key} key")
        return None

    generate_data = output[-1][generate_key]

    if "messages" not in generate_data:
        logging.error(f"Missing messages in {generate_key}")
        return None

    messages = generate_data["messages"]
    if not messages or len(messages) == 0:
        logging.error("No messages in generate output")
        return None

    return str(messages[0])


def parse_agent_output(output: list) -> tuple[str, list[ContextSource], list[str]]:
    default_response = "LLM response extraction failed"
    context_sources: list[ContextSource] = []
    tools: list[str] = []

    if not validate_output_structure(output):
        log_invalid_output(output)
        return default_response, context_sources, tools

    is_rag_agent, generate_key = get_agent_type(output)

    llm_response = extract_llm_response(output, generate_key)
    if llm_response is None:
        return default_response, context_sources, tools

    if is_rag_agent:
        context_sources = extract_rag_context_sources(output)
        # rag_agent can select several tools, but rag_route runs only one
        # retrieve_* node. Report the node that ran.
        tools = [
            key
            for element in output[1:-1]
            if isinstance(element, dict)
            for key in element
            if key.startswith("retrieve_")
        ]
    else:
        context_sources, tools = extract_mcp_context_sources(output)

    return llm_response, context_sources, tools


_rg: Optional[RetrieverGraph] = None
_rg_started = threading.Event()
_rg_ready = threading.Event()
# Set when the build failed, for example on a 429 from the embeddings API.
# The graph then never becomes ready, and the readiness probe says so.
_rg_error: Optional[str] = None


def get_graph() -> Optional[RetrieverGraph]:
    """Return the initialized graph, or None if not ready yet."""
    return _rg if _rg_ready.is_set() else None


def _initialize_graph() -> None:
    """Build and initialize the RetrieverGraph (runs in background thread)."""
    global _rg, _rg_error
    try:
        graph = RetrieverGraph(
            llm_model=llm,
            embeddings_config=embeddings_config,
            reranking_model_name=hf_reranker,
            use_cuda=use_cuda,
            inbuilt_tool_calling=True,
            fast_mode=fast_mode,
            debug=debug,
            enable_mcp=enable_mcp,
        )
        graph.initialize()
    except Exception as error:
        _rg_error = f"{type(error).__name__}: {error}"
        # Re-raise, so the thread still logs the traceback.
        raise
    _rg = graph
    _rg_ready.set()


def start_graph_init() -> None:
    """Start graph initialization in a background thread (idempotent)."""
    if _rg_started.is_set():
        return
    _rg_started.set()
    threading.Thread(target=_initialize_graph, daemon=True).start()


def reset_graph_state_for_testing() -> None:
    """Reset graph state so tests can simulate a fresh startup."""
    global _rg, _rg_error
    _rg = None
    _rg_error = None
    _rg_started.clear()
    _rg_ready.clear()


@router.get("/ready")
async def ready() -> dict[str, str]:
    """Readiness probe: "ready", "initializing", or "failed" with the error."""
    if _rg_ready.is_set():
        return {"status": "ready"}
    if _rg_error is not None:
        return {"status": "failed", "error": _rg_error}
    return {"status": "initializing"}


MAX_IN_MEMORY_CONVERSATIONS = int(os.getenv("MAX_IN_MEMORY_CONVERSATIONS", "1000"))
chat_history: OrderedDict[UUID, list[dict[str, str]]] = OrderedDict()


def add_conversation_to_history(conversation_uuid: UUID) -> None:
    """Registers a new conversation, evicting the oldest one if over capacity."""
    chat_history[conversation_uuid] = []
    if len(chat_history) > MAX_IN_MEMORY_CONVERSATIONS:
        chat_history.popitem(last=False)


_conversation_locks: dict[UUID, asyncio.Lock] = {}
# Requests that hold or wait for each lock. The last one removes the lock.
_conversation_lock_users: Counter[UUID] = Counter()


@asynccontextmanager
async def lock_conversation(
    conversation_uuid: UUID | None,
) -> AsyncGenerator[None, None]:
    """Lets one question of the conversation run at a time, in arrival order.

    The history pairs each answer with the question stored just before it, so
    each question stores its message, runs the graph, and stores its answer
    before the next question in the conversation starts. A question without a
    conversation_uuid starts a new conversation and has nothing to wait for.
    """
    if conversation_uuid is None:
        yield
        return
    lock = _conversation_locks.setdefault(conversation_uuid, asyncio.Lock())
    _conversation_lock_users[conversation_uuid] += 1
    try:
        async with lock:
            yield
    finally:
        _conversation_lock_users[conversation_uuid] -= 1
        if not _conversation_lock_users[conversation_uuid]:
            del _conversation_lock_users[conversation_uuid]
            del _conversation_locks[conversation_uuid]


def get_history_str(db: Session | None, conversation_uuid: UUID | None) -> str:
    if use_db and db and conversation_uuid:
        try:
            history = crud.get_conversation_history(db, conversation_uuid)
        except SQLAlchemyError:
            # Clear the failed transaction so later writes in this request work.
            db.rollback()
            logging.error("Failed to retrieve conversation history", exc_info=True)
            return ""
        history_str = ""
        for i in history:
            user_msg = i.get("User", "")
            ai_msg = i.get("AI", "")
            if user_msg and ai_msg:
                history_str += f"User : {user_msg}\nAI : {ai_msg}\n\n"
        return history_str
    elif conversation_uuid and conversation_uuid in chat_history:
        history_str = ""
        for msg in chat_history[conversation_uuid]:
            user_msg = msg.get("User", "")
            ai_msg = msg.get("AI", "")
            if user_msg and ai_msg:
                history_str += f"User : {user_msg}\nAI : {ai_msg}\n\n"
        return history_str
    return ""


def get_optional_db(db: Session = Depends(get_db)) -> Session | None:
    return db if use_db else None


@router.post(
    "/agent-retriever",
    response_model=ChatResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def get_agent_response(
    user_input: UserInput, db: Session | None = Depends(get_optional_db)
) -> ChatResponse | StreamingResponse:
    """Processes a user query using the retriever agent, maintains conversation context, and returns the generated response along with relevant context sources and tools used.

    With "stream": true in the body, the response is the same event stream
    as POST /agent-retriever/stream.
    """
    if user_input.stream:
        return await get_agent_response_streaming(user_input, db)

    user_question = user_input.query

    conversation_uuid = user_input.conversation_uuid

    async with lock_conversation(conversation_uuid):
        # None when the database is disabled or a write fails; history then
        # stays in memory for this request.
        persist_db = db if use_db else None
        if persist_db is not None:
            try:
                # create_message titles the conversation with this question.
                conversation = crud.get_or_create_conversation(
                    persist_db, conversation_uuid=conversation_uuid
                )
                conversation_uuid = conversation.uuid

                crud.create_message(
                    db=persist_db,
                    conversation_uuid=conversation.uuid,
                    role="user",
                    content=user_question,
                )
            except SQLAlchemyError:
                logging.error("Failed to persist user message", exc_info=True)
                persist_db = None

        if persist_db is None:
            if conversation_uuid is None:
                from uuid import uuid4

                conversation_uuid = uuid4()
            if conversation_uuid not in chat_history:
                add_conversation_to_history(conversation_uuid)

        inputs = {
            "messages": [
                ("user", user_question),
            ],
            "chat_history": get_history_str(persist_db, conversation_uuid),
        }

        graph = get_graph()
        if graph is not None and graph.graph is not None:
            compiled_graph = graph.graph
            # The graph runs synchronously, for seconds: retrieval, reranking,
            # and the LLM calls. A worker thread runs it, so the event loop
            # keeps serving other requests, such as /healthcheck, meanwhile.
            output = await run_in_threadpool(
                lambda: list(compiled_graph.stream(inputs, stream_mode="updates"))
            )
        else:
            raise HTTPException(
                status_code=503,
                detail="Graph is still initializing. Please retry shortly.",
            )

        llm_response, context_sources, tools = parse_agent_output(output)

        context_sources_dict: dict[str, Any] = {
            "sources": [
                {"source": cs.source, "context": cs.context} for cs in context_sources
            ]
        }

        if persist_db is not None and conversation_uuid:
            try:
                crud.create_message(
                    db=persist_db,
                    conversation_uuid=conversation_uuid,
                    role="assistant",
                    content=llm_response,
                    context_sources=context_sources_dict,
                    tools=tools,
                )
            except SQLAlchemyError:
                logging.error("Failed to persist assistant message", exc_info=True)
        else:
            if conversation_uuid:
                chat_history[conversation_uuid].append(
                    {"User": user_question, "AI": llm_response}
                )

    response: dict[str, Any]
    if user_input.list_sources and user_input.list_context:
        response = {
            "response": llm_response,
            "context_sources": context_sources,
            "tools": tools,
        }
    elif user_input.list_sources:
        response = {
            "response": llm_response,
            "context_sources": [
                ContextSource(context="", source=cs.source) for cs in context_sources
            ],
            "tools": tools,
        }
    elif user_input.list_context:
        response = {
            "response": llm_response,
            "context_sources": [
                ContextSource(context=cs.context, source="") for cs in context_sources
            ],
            "tools": tools,
        }
    else:
        response = {
            "response": llm_response,
            "context_sources": [ContextSource(context="", source="")],
            "tools": tools,
        }

    return ChatResponse(**response)


async def get_response_stream(user_input: UserInput, db: Session | None) -> Any:
    user_question = user_input.query

    conversation_uuid = user_input.conversation_uuid

    # None when the database is disabled or a write fails; history then stays
    # in memory for this request.
    persist_db = db if use_db else None
    if persist_db is not None:
        try:
            # create_message titles the conversation with this question.
            conversation = crud.get_or_create_conversation(
                persist_db, conversation_uuid=conversation_uuid
            )
            conversation_uuid = conversation.uuid

            crud.create_message(
                db=persist_db,
                conversation_uuid=conversation.uuid,
                role="user",
                content=user_question,
            )
        except SQLAlchemyError:
            logging.error("Failed to persist user message", exc_info=True)
            persist_db = None

    if persist_db is None:
        if conversation_uuid is None:
            from uuid import uuid4

            conversation_uuid = uuid4()
        if conversation_uuid not in chat_history:
            add_conversation_to_history(conversation_uuid)

    inputs = {
        "messages": [
            ("user", user_question),
        ],
        "chat_history": get_history_str(persist_db, conversation_uuid),
    }

    urls: list[str] = []
    current_llm_call_count = 1
    chunks: list[str] = []

    graph = get_graph()
    if graph is not None and graph.graph is not None:
        async for event in graph.graph.astream_events(inputs, version="v2"):
            chunk = event["event"]

            if chunk == "on_chat_model_end":
                current_llm_call_count += 1

            if chunk == "on_retriever_start" or chunk == "on_retriever_end":
                event_data: Any = event.get("data", {})
                output_docs: list[Any] = event_data.get("output", [])
                for document in output_docs:
                    urls.append(document.metadata["url"])

            if chunk == "on_chat_model_stream" and current_llm_call_count == 2:
                event_data_chunk: Any = event.get("data", {})
                message_content: Any = event_data_chunk.get("chunk", {})
                if isinstance(message_content, AIMessageChunk):
                    # Gemini 3 returns content as a list of blocks.
                    msg = str(message_content.text)
                else:
                    msg = None

                if msg:
                    chunks.append(msg)
                    yield msg + "\n\n"
    else:
        yield "Error: Graph is still initializing. Please retry shortly.\n\n"
        return

    urls = list(set(urls))
    yield f"Sources: {', '.join(urls)}\n\n"

    full_response = "".join(chunks)

    if persist_db is not None and conversation_uuid:
        try:
            context_sources_dict: dict[str, Any] = {
                "sources": [{"source": url, "context": ""} for url in urls]
            }
            crud.create_message(
                db=persist_db,
                conversation_uuid=conversation_uuid,
                role="assistant",
                content=full_response,
                context_sources=context_sources_dict,
                tools=[],
            )
        except SQLAlchemyError:
            logging.error("Failed to persist assistant message", exc_info=True)
    else:
        if conversation_uuid:
            chat_history[conversation_uuid].append(
                {"User": user_question, "AI": full_response}
            )


@router.post("/agent-retriever/stream", response_class=StreamingResponse)
async def get_agent_response_streaming(
    user_input: UserInput, db: Session | None = Depends(get_optional_db)
) -> StreamingResponse:
    """Provides real-time streaming of the agent's response as it's being generated."""
    return StreamingResponse(
        get_response_stream(user_input, db), media_type="text/event-stream"
    )


@router.post("", response_model=ConversationResponse, status_code=201)
async def create_conversation(db: Session = Depends(get_db)) -> ConversationResponse:
    """Creates a new conversation with an auto-generated UUID identifier."""
    if not use_db:
        raise HTTPException(status_code=503, detail=DB_DISABLED_MSG)
    try:
        new_conversation = crud.create_conversation(
            db, conversation_uuid=None, title=None
        )
    except SQLAlchemyError:
        logging.error("Failed to create conversation", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to create conversation")
    return ConversationResponse.model_validate(new_conversation)


@router.get("", response_model=list[ConversationListResponse])
async def list_conversations(
    skip: int = 0, limit: int = 100, db: Session = Depends(get_db)
) -> list[ConversationListResponse]:
    """Retrieves a paginated list of all conversations without their messages."""
    if not use_db:
        raise HTTPException(status_code=503, detail=DB_DISABLED_MSG)
    try:
        conversations = crud.get_all_conversations(db, skip=skip, limit=limit)
    except SQLAlchemyError:
        logging.error("Failed to list conversations", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to list conversations")
    return [ConversationListResponse.model_validate(conv) for conv in conversations]


@router.get("/{id}", response_model=ConversationResponse)
async def get_conversation(
    id: UUID, db: Session = Depends(get_db)
) -> ConversationResponse:
    """Retrieves a complete conversation including all associated messages."""
    if not use_db:
        raise HTTPException(status_code=503, detail=DB_DISABLED_MSG)
    try:
        conversation = crud.get_conversation(db, id)
    except SQLAlchemyError:
        logging.error("Failed to get conversation", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to get conversation")
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationResponse.model_validate(conversation)


@router.patch("/{id}", response_model=ConversationListResponse)
async def update_conversation(
    id: UUID, update: ConversationUpdateInput, db: Session = Depends(get_db)
) -> ConversationListResponse:
    """Renames a conversation and returns it without its messages."""
    if not use_db:
        raise HTTPException(status_code=503, detail=DB_DISABLED_MSG)
    try:
        conversation = crud.update_conversation_title(db, id, update.title)
    except SQLAlchemyError:
        logging.error("Failed to rename conversation", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to rename conversation")
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationListResponse.model_validate(conversation)


@router.delete("/{id}", status_code=204)
async def delete_conversation(id: UUID, db: Session = Depends(get_db)) -> None:
    """Permanently removes a conversation and all associated messages from the database."""
    if not use_db:
        raise HTTPException(status_code=503, detail=DB_DISABLED_MSG)
    try:
        conversation = crud.get_conversation(db, id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        crud.delete_conversation(db, id)
    except HTTPException:
        raise
    except SQLAlchemyError:
        logging.error("Failed to delete conversation", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to delete conversation")
