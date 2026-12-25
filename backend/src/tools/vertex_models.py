"""Vertex AI settings for the Gemini chat and embedding models."""

import os
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

# Vertex AI serves Gemini 3 models from the global endpoint. Regional
# endpoints such as us-central1 answer 404 "Publisher model ... not found".
_GLOBAL_ONLY_PREFIX = "gemini-3"

_DEFAULT_LOCATION = "us-central1"


def vertex_model_kwargs(model_name: str) -> dict[str, Any]:
    """Return langchain-google-genai arguments that call the model on Vertex AI.

    Set the location explicitly so the client uses application default
    credentials even when GOOGLE_API_KEY is set for other services.
    """
    if model_name.startswith(_GLOBAL_ONLY_PREFIX):
        location = "global"
    else:
        location = os.getenv("GOOGLE_CLOUD_LOCATION") or _DEFAULT_LOCATION
    return {"model": model_name, "vertexai": True, "location": location}


def create_vertex_chat(temperature: float) -> ChatGoogleGenerativeAI:
    """Build the configured Gemini model for the API, CLI and ORFS."""
    version = os.getenv("GOOGLE_GEMINI")
    if version in {"1_pro", "1.5_flash", "1.5_pro"}:
        raise ValueError(
            f"Gemini {version} is disabled. Use 3.6_flash, 2.5_flash or 2.5_pro."
        )
    if version == "3.6_flash":
        # Gemini 3.6 Flash has fixed sampling parameters.
        return ChatGoogleGenerativeAI(**vertex_model_kwargs("gemini-3.6-flash"))
    if version in {"2.5_flash", "2.5_pro"}:
        model = "gemini-2.5-flash" if version == "2.5_flash" else "gemini-2.5-pro"
        return ChatGoogleGenerativeAI(
            **vertex_model_kwargs(model), temperature=temperature
        )
    raise ValueError(
        f"Invalid GOOGLE_GEMINI value: {version}. Use 3.6_flash, 2.5_flash or 2.5_pro."
    )
