from typing import Any, NamedTuple

import requests

from config import Settings

API_URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT = (10, 60)  # (connect seconds, read seconds)
DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_TOKENS = 500

STATUS_MESSAGES = {
    400: "OpenRouter rejected the request (400 Bad Request).",
    401: "OpenRouter rejected the API key (401 Unauthorized).",
    402: "OpenRouter account has insufficient credits (402 Payment Required).",
    403: "OpenRouter refused the request (403 Forbidden).",
    404: "OpenRouter could not find the model or endpoint (404 Not Found).",
    408: "OpenRouter timed out processing the request (408).",
    429: "OpenRouter rate limit reached (429 Too Many Requests).",
}


class OpenRouterError(Exception):
    """A sanitized, user-safe error from the OpenRouter client."""


class TruncatedEmptyReplyError(OpenRouterError):
    """The output-token limit was reached before any reply text was produced.

    The request still succeeded and may have been billed, so the API's usage
    field is kept on the error (None when the response has no usage field).
    """

    def __init__(self, message: str, usage: Any):
        super().__init__(message)
        self.usage = usage


class Completion(NamedTuple):
    """The assistant's reply text, the API's usage field, and whether the reply was cut off.

    usage is exactly what the API returned under "usage" (not interpreted or
    filled in), or None when the response has no usage field.
    truncated is True when the output-token limit stopped the reply
    (finish_reason "length"), so the text may be incomplete.
    """

    text: str
    usage: Any
    truncated: bool = False


def complete(
    messages: list[dict[str, str]],
    settings: Settings,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Send a chat completion request and return the assistant's reply text."""
    return complete_with_usage(messages, settings, temperature, max_tokens).text


def complete_with_usage(
    messages: list[dict[str, str]],
    settings: Settings,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Completion:
    """Send one chat completion request and return the reply text and usage."""
    if not settings.api_key:
        raise OpenRouterError("OpenRouter API key is not configured.")

    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT)
    except requests.exceptions.Timeout:
        raise OpenRouterError("OpenRouter request timed out.") from None
    except requests.exceptions.ConnectionError:
        raise OpenRouterError("Could not connect to OpenRouter.") from None
    except requests.exceptions.RequestException:
        raise OpenRouterError("OpenRouter request failed.") from None

    if not response.ok:
        status = response.status_code
        if status in STATUS_MESSAGES:
            raise OpenRouterError(STATUS_MESSAGES[status])
        if status >= 500:
            raise OpenRouterError(f"OpenRouter server error ({status}).")
        raise OpenRouterError(f"OpenRouter request failed with status {status}.")

    try:
        data = response.json()
    except ValueError:
        raise OpenRouterError("OpenRouter returned invalid JSON.") from None

    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise OpenRouterError("OpenRouter returned an unexpected response format.") from None

    # data is a dict here: the content lookup above would have failed otherwise.
    usage = data.get("usage")
    truncated = isinstance(choice, dict) and choice.get("finish_reason") == "length"

    if not isinstance(content, str) or not content.strip():
        if truncated:
            raise TruncatedEmptyReplyError(
                "The Max output tokens limit was reached before any reply text was produced.",
                usage,
            )
        raise OpenRouterError("OpenRouter returned an empty response.")

    return Completion(text=content.strip(), usage=usage, truncated=truncated)
