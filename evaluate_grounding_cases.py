"""Evaluate fixed (offline-written) interview questions against a knowledge section
with the existing judges, and compare the verdicts with the expected ones.

Checks: English and Single question (evaluate_response.evaluate) and
Grounded (practice_with_knowledge.evaluate_grounding). No questions are generated.

Usage: python evaluate_grounding_cases.py
"""

import sys

from config import load_settings
from evaluate_response import CRITERIA, evaluate
from practice_with_knowledge import evaluate_grounding
from retrieve_knowledge import KNOWLEDGE_FILE, load_sections

# (source section heading, fixed question, {criterion: expected verdict})
CASES = [
    (
        "Python and APIs",
        "How would you train a convolutional neural network?",
        {"English": "Pass", "Single question": "Pass", "Grounded": "Fail"},
    ),
]

ALL_CRITERIA = [*CRITERIA, "Grounded"]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        sections = dict(load_sections(KNOWLEDGE_FILE))
    except OSError:
        print(f"Could not read {KNOWLEDGE_FILE}", file=sys.stderr)
        return 1

    settings = load_settings()
    print(f"Model: {settings.model}")

    matched = 0
    total = len(CASES) * len(ALL_CRITERIA)
    for number, (heading, question, expected) in enumerate(CASES, start=1):
        print()
        print(f"Case {number}:")
        print(f"  Source:   ## {heading}")
        print(f"  Question: {question}")

        body = sections.get(heading)
        if body is None:
            print(f"  Source section '{heading}' not found in {KNOWLEDGE_FILE.name}; case skipped.")
            continue

        # Error messages from both judges are sanitized and never include the API key.
        actual: dict[str, tuple[str | None, str]] = {}
        results, error = evaluate(question, settings)
        for criterion in CRITERIA:
            actual[criterion] = results[criterion] if results else (None, error)
        grounding, grounding_error = evaluate_grounding(heading, body, question, settings)
        actual["Grounded"] = grounding if grounding else (None, grounding_error)

        for criterion in ALL_CRITERIA:
            verdict, reason = actual[criterion]
            result = "MATCH" if verdict == expected[criterion] else "MISMATCH"
            matched += result == "MATCH"
            print(f"  {criterion}:")
            print(f"    Expected verdict: {expected[criterion]}")
            print(f"    Actual verdict:   {verdict or 'none'}")
            print(f"    Reason:           {reason}")
            print(f"    Result:           {result}")

    print()
    print(f"{matched}/{total} verdicts matched expectations.")
    return 0 if matched == total else 1


if __name__ == "__main__":
    sys.exit(main())
