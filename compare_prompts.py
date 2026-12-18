"""Compare the zero-shot, few-shot, guided-reasoning, role-focused and rubric-based
interview prompts on the same conversation.

Sends one request per prompt version, using the same model and request settings
(openrouter_client.complete), and prints each version's name and response.
"""

import sys

from config import load_settings
from openrouter_client import OpenRouterError, complete
from prompts import (
    build_few_shot_system_prompt,
    build_guided_reasoning_system_prompt,
    build_role_focused_system_prompt,
    build_rubric_system_prompt,
    build_zero_shot_system_prompt,
)

JOB = "AI Engineer"
LEVEL = "Junior"

CONVERSATION = [
    {"role": "assistant", "content": "What is a Python project you are proud of?"},
    {"role": "user", "content": "I built a chatbot, but sometimes it invents information."},
]

PROMPT_VERSIONS = [
    ("Zero-shot", build_zero_shot_system_prompt),
    ("Few-shot", build_few_shot_system_prompt),
    ("Guided reasoning", build_guided_reasoning_system_prompt),
    ("Role-focused", build_role_focused_system_prompt),
    ("Rubric-based", build_rubric_system_prompt),
]


def build_messages(build_prompt) -> list[dict[str, str]]:
    return [{"role": "system", "content": build_prompt(JOB, LEVEL)}] + CONVERSATION


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    settings = load_settings()  # loaded once, so both versions use the same model
    print(f"Model: {settings.model}")
    print(f"Role: {JOB} / Level: {LEVEL}")

    failed = False
    for name, build_prompt in PROMPT_VERSIONS:
        print()
        print(f"=== {name} ===")
        try:
            print(complete(build_messages(build_prompt), settings))
        except OpenRouterError as error:
            # OpenRouterError messages are already sanitized and never include the API key.
            print(f"Request failed: {error}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
