from fastapi import FastAPI
from .routers import healthcheck, helpers, ui, conversations
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from src.database.config import init_database
import logging
from typing import AsyncGenerator

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize database on startup and start graph background init."""
    logger.info("Initializing database connection...")
    init_database()
    logger.info("Starting graph initialization in background...")
    from .routers.conversations import start_graph_init
    start_graph_init()
    yield
    logger.info("Shutting down...")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
app.include_router(healthcheck.router)
app.include_router(helpers.router)
app.include_router(ui.router)
app.include_router(conversations.router)
