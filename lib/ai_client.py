"""
AI model client for image analysis via OpenAI-compatible API.

Supports any local AI server exposing /v1/chat/completions (e.g. LM Studio, Ollama).
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import requests  # type: ignore

from lib.image_utils import encode_image_to_base64

logger = logging.getLogger(__name__)

# Prompt that asks the model to return tags + description in a single JSON response
TAG_PROMPT = """\
Analyze the image and return a JSON object with:

1. "tags" – a list of concise, descriptive keyword strings useful for searching
   and categorizing the image.
2. "description" – a short one- or two-sentence caption describing the image.

Example:
{
  "tags": ["Sunset", "Beach", "Ocean"],
  "description": "A golden sunset over a calm ocean beach."
}

The result MUST be a valid JSON object and nothing else."""


def _strip_markdown_fences(text: str) -> str:
    """Remove optional ```json … ``` fences returned by some models.

    Args:
        text: Raw model output that may be wrapped in markdown code fences.

    Returns:
        The cleaned JSON string.
    """
    text = text.strip()
    if text.startswith('```json'):
        text = text[7:]
    elif text.startswith('```'):
        text = text[3:]
    if text.endswith('```'):
        text = text[:-3]
    return text.strip()


def query_image(
    image_path: Path,
    api_url: str = "http://127.0.0.1:1234",
    model: str = "google/gemma-3n-e4b",
    timeout: int = 120,
) -> Optional[Dict]:
    """Send an image to the AI model and return the parsed JSON response.

    The model is prompted to return ``{"tags": [...], "description": "..."}``.

    Args:
        image_path: Path to the image file to analyze.
        api_url: Base URL of the OpenAI-compatible API server.
        model: Model identifier to use for the request.
        timeout: Request timeout in seconds.

    Returns:
        Parsed dict with ``tags`` (list[str]) and ``description`` (str) keys,
        or ``None`` on failure.
    """
    try:
        image_base64 = encode_image_to_base64(image_path)

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": TAG_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            },
                        },
                    ],
                }
            ],
            "max_tokens": 500,
            "temperature": 0.3,
        }

        response = requests.post(
            f"{api_url}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )

        if response.status_code != 200:
            logger.error(
                f"API request failed for {image_path}: "
                f"{response.status_code} – {response.text}"
            )
            return None

        content = (
            response.json()
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        content = _strip_markdown_fences(content)

        data = json.loads(content)

        # Validate structure
        if not isinstance(data, dict):
            logger.error(f"AI response is not a JSON object for {image_path}")
            return None

        tags = data.get("tags")
        if not isinstance(tags, list):
            logger.error(f"Missing or invalid 'tags' list for {image_path}")
            return None

        # Clean tags
        clean_tags: List[str] = [
            t.strip() for t in tags if isinstance(t, str) and t.strip()
        ]
        if not clean_tags:
            logger.error(f"No valid tags returned for {image_path}")
            return None

        description = data.get("description", "")
        if not isinstance(description, str):
            description = ""

        return {"tags": clean_tags, "description": description.strip()}

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON response for {image_path}: {e}")
        return None
    except requests.exceptions.Timeout:
        logger.error(f"API request timed out for {image_path}")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"API request error for {image_path}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error calling AI model for {image_path}: {e}")
        return None
