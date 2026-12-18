import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "openai/gpt-6-luna"
# Models selectable in the app's Developer settings.
ALLOWED_MODELS = (
    "openai/gpt-6-luna",
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6.1-sol",
)

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    model: str


def load_settings() -> Settings:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    model = os.getenv("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL
    return Settings(api_key=api_key, model=model)


def default_allowed_model(settings: Settings) -> str:
    """Return the configured model if it is allowed, otherwise DEFAULT_MODEL."""
    return settings.model if settings.model in ALLOWED_MODELS else DEFAULT_MODEL


def with_model(settings: Settings, model: str) -> Settings:
    """Return a copy of settings using model, which must be in ALLOWED_MODELS."""
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Model is not allowed: {model}")
    return replace(settings, model=model)
