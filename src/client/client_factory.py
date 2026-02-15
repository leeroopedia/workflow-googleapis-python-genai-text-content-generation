"""Factory for creating Google GenAI client instances.

Supports two authentication modes:
  - Gemini Developer API: uses an API key
  - Vertex AI: uses Google Cloud project credentials
"""

import logging
import os
from typing import Optional

from google import genai

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    vertexai: bool = False,
    project: Optional[str] = None,
    location: Optional[str] = None,
) -> genai.Client:
    """Create and return a configured GenAI client.

    The function resolves credentials in this order:
      1. Explicit arguments passed to this function.
      2. Environment variables (GOOGLE_API_KEY, GOOGLE_GENAI_USE_VERTEXAI,
         GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION).

    Args:
        api_key: API key for the Gemini Developer API.
        vertexai: Whether to use Vertex AI endpoints.
        project: Google Cloud project ID (Vertex AI only).
        location: Google Cloud region (Vertex AI only).

    Returns:
        A configured ``genai.Client`` instance.

    Raises:
        ValueError: If neither an API key nor Vertex AI credentials are provided.
    """
    # Resolve from environment if not explicitly provided
    api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    vertexai = vertexai or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
    project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = location or os.environ.get("GOOGLE_CLOUD_LOCATION")

    if vertexai:
        logger.info("Initializing GenAI client with Vertex AI (project=%s, location=%s)", project, location)
        client = genai.Client(vertexai=True, project=project, location=location)
    elif api_key:
        logger.info("Initializing GenAI client with Gemini Developer API")
        client = genai.Client(api_key=api_key)
    else:
        raise ValueError(
            "No credentials provided. Set GOOGLE_API_KEY for the Gemini Developer API, "
            "or set GOOGLE_GENAI_USE_VERTEXAI=true with GOOGLE_CLOUD_PROJECT and "
            "GOOGLE_CLOUD_LOCATION for Vertex AI."
        )

    logger.info("GenAI client initialized successfully")
    return client
