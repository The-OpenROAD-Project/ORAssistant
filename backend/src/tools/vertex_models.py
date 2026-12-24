"""Vertex AI settings for the Gemini chat and embedding models."""

import os
from typing import Any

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
