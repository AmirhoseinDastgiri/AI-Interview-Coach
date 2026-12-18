"""Find the section of knowledge/ai_engineering.md that best matches a topic,
using simple keyword matching. No API calls.

Usage: python retrieve_knowledge.py
"""

import re
import sys
from pathlib import Path

KNOWLEDGE_FILE = Path(__file__).resolve().parent / "knowledge" / "ai_engineering.md"

# A heading match counts more than a match in the section text.
HEADING_WEIGHT = 3

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "its", "me", "of", "on", "or", "should",
    "such", "tell", "than", "that", "the", "their", "this", "to", "what", "when",
    "which", "with", "about", "explain", "rather", "not", "own",
}


def tokenize(text: str) -> set[str]:
    """Lowercase words, without stopwords, with a trailing plural 's' removed."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in words
        if word not in STOPWORDS
    }


def load_sections(path: Path) -> list[tuple[str, str]]:
    """Return (heading, body) pairs for every '## ' section in the file."""
    sections = []
    heading, body = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if heading:
                sections.append((heading, "\n".join(body).strip()))
            heading, body = line[3:].strip(), []
        elif heading:
            body.append(line)
    if heading:
        sections.append((heading, "\n".join(body).strip()))
    return sections


def score(query_words: set[str], heading: str, body: str) -> int:
    heading_hits = len(query_words & tokenize(heading))
    body_hits = len(query_words & tokenize(body))
    return heading_hits * HEADING_WEIGHT + body_hits


def best_section(query: str, sections: list[tuple[str, str]]) -> tuple[str, str, int] | None:
    query_words = tokenize(query)
    if not query_words:
        return None
    # max() keeps the first section on ties, so earlier sections win.
    heading, body = max(sections, key=lambda s: score(query_words, *s))
    best = score(query_words, heading, body)
    return (heading, body, best) if best > 0 else None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        sections = load_sections(KNOWLEDGE_FILE)
    except OSError:
        print(f"Could not read {KNOWLEDGE_FILE}", file=sys.stderr)
        return 1
    if not sections:
        print("No '## ' sections found in the knowledge file.", file=sys.stderr)
        return 1

    print(f"Loaded {len(sections)} sections. Enter a topic (empty line or 'quit' to exit).")
    while True:
        try:
            query = input("\nTopic: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not query or query.lower() in {"quit", "exit"}:
            return 0

        match = best_section(query, sections)
        if match is None:
            print("No relevant section found.")
            continue
        heading, body, points = match
        print(f"\n## {heading}  (score {points})")
        print(body)


if __name__ == "__main__":
    sys.exit(main())
