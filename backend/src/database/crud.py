import logging
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from .models import Conversation, Message
from uuid import UUID

logger = logging.getLogger(__name__)

# An untitled conversation takes its first question, cut to this length, as
# its title.
QUESTION_TITLE_LENGTH = 100

# The LLM gets at most this many messages of a conversation.
HISTORY_MESSAGE_LIMIT = 100


def create_conversation(
    db: Session, conversation_uuid: Optional[UUID] = None, title: Optional[str] = None
) -> Conversation:
    conversation = (
        Conversation(uuid=conversation_uuid, title=title)
        if conversation_uuid
        else Conversation(title=title)
    )
    try:
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    except SQLAlchemyError:
        db.rollback()
        logger.error("Failed to create conversation", exc_info=True)
        raise
    return conversation


def get_conversation(db: Session, conversation_uuid: UUID) -> Optional[Conversation]:
    return db.query(Conversation).filter(Conversation.uuid == conversation_uuid).first()


def get_or_create_conversation(
    db: Session, conversation_uuid: Optional[UUID] = None, title: Optional[str] = None
) -> Conversation:
    if conversation_uuid:
        conversation = get_conversation(db, conversation_uuid)
        if conversation:
            return conversation
    return create_conversation(db, conversation_uuid, title)


def get_all_conversations(
    db: Session, skip: int = 0, limit: int = 100
) -> list[Conversation]:
    return (
        db.query(Conversation)
        .order_by(Conversation.updated_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


def update_conversation_title(
    db: Session, conversation_uuid: UUID, title: str
) -> Optional[Conversation]:
    conversation = get_conversation(db, conversation_uuid)
    if conversation:
        try:
            conversation.title = title
            db.commit()
            db.refresh(conversation)
        except SQLAlchemyError:
            db.rollback()
            logger.error("Failed to update conversation title", exc_info=True)
            raise
    return conversation


def delete_conversation(db: Session, conversation_uuid: UUID) -> bool:
    conversation = get_conversation(db, conversation_uuid)
    if conversation:
        try:
            db.delete(conversation)
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            logger.error("Failed to delete conversation", exc_info=True)
            raise
        return True
    return False


def create_message(
    db: Session,
    conversation_uuid: UUID,
    role: str,
    content: str,
    context_sources: Optional[dict] = None,
    tools: Optional[list] = None,
) -> Message:
    """Adds a message and updates its conversation in the same commit.

    The conversation list sorts by updated_at and shows the title, so each
    message sets updated_at, and a user message titles an untitled
    conversation.
    """
    message = Message(
        conversation_uuid=conversation_uuid,
        role=role,
        content=content,
        context_sources=context_sources,
        tools=tools,
    )
    try:
        db.add(message)
        conversation = db.get(Conversation, conversation_uuid)
        if conversation is not None:
            conversation.updated_at = datetime.now(timezone.utc)
            if role == "user" and not conversation.title:
                conversation.title = content[:QUESTION_TITLE_LENGTH]
        db.commit()
        db.refresh(message)
    except SQLAlchemyError:
        db.rollback()
        logger.error("Failed to create message", exc_info=True)
        raise
    return message


def get_message(db: Session, message_id: UUID) -> Optional[Message]:
    return db.query(Message).filter(Message.uuid == message_id).first()


def get_conversation_messages(
    db: Session, conversation_uuid: UUID, skip: int = 0, limit: int = 100
) -> list[Message]:
    return (
        db.query(Message)
        .filter(Message.conversation_uuid == conversation_uuid)
        .order_by(Message.created_at)
        .offset(skip)
        .limit(limit)
        .all()
    )


def delete_message(db: Session, message_id: UUID) -> bool:
    message = get_message(db, message_id)
    if message:
        try:
            db.delete(message)
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            logger.error("Failed to delete message", exc_info=True)
            raise
        return True
    return False


def get_conversation_history(
    db: Session, conversation_uuid: UUID
) -> list[dict[str, str]]:
    # Read the latest messages, so a long conversation forgets its start.
    latest = (
        db.query(Message)
        .filter(Message.conversation_uuid == conversation_uuid)
        .order_by(Message.created_at.desc())
        .limit(HISTORY_MESSAGE_LIMIT)
        .all()
    )
    messages = reversed(latest)
    history = []
    current_pair: dict[str, str] = {}

    for message in messages:
        if message.role == "user":
            if current_pair:
                history.append(current_pair)
            current_pair = {"User": message.content}
        elif message.role == "assistant" and current_pair:
            current_pair["AI"] = message.content
            history.append(current_pair)
            current_pair = {}

    if current_pair:
        history.append(current_pair)

    return history
