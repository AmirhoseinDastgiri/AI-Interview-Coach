"""Build and save a local JSON usage report for a finished interview.

Each usage entry recorded by the app looks like:
    {"request": "reply", "model": "openai/...", "usage": <API usage dict or None>,
     "truncated": <True if the output-token limit cut the reply off>}

The usage fields read are those OpenRouter returns: prompt_tokens, completion_tokens,
total_tokens and cost (OpenRouter credits, which are denominated in USD).
Missing values are reported as missing, never counted as zero.
"""

import itertools
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPORTS_DIR = Path(__file__).resolve().parent / "reports"

# report field -> usage field in the API response
FIELDS = {
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    "total_tokens": "total_tokens",
    "cost_usd": "cost",
}

FAILED_REQUESTS_NOTE = (
    "Failed requests are not recorded here and may have incurred costs. "
    "A failed opening-question request happens before the interview starts and is not counted; "
    "one stopped by the token limit before producing text is saved as a separate "
    "failed-start report."
)
FAILED_START_NOTE = (
    "This request was made while starting an interview, but no interview started. "
    "Its usage is not included in any interview report."
)
MISSING_USAGE_NOTE = (
    "Usage was missing for some requests; totals for those fields are null, not zero. "
    "reported_sum covers only the requests that reported a value."
)
TRUNCATED_NOTE = (
    "Some replies were cut off by the max output tokens limit (truncated_requests). "
    "This includes any that produced no text: their usage is recorded, but no reply was saved."
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _request_labels(entries: list[dict]) -> list[str]:
    """Readable labels such as 'opening_question', 'reply #1', 'reply #2', 'final_summary'."""
    names = [entry.get("request", "request") for entry in entries]
    totals = Counter(names)
    seen: Counter[str] = Counter()
    labels = []
    for name in names:
        seen[name] += 1
        labels.append(f"{name} #{seen[name]}" if totals[name] > 1 else name)
    return labels


def _summarize_field(entries: list[dict], labels: list[str], usage_key: str, is_cost: bool) -> dict:
    values, missing_in = [], []
    for entry, label in zip(entries, labels):
        usage = entry.get("usage")
        value = usage.get(usage_key) if isinstance(usage, dict) else None
        if _is_number(value):
            values.append(value)
        else:
            missing_in.append(label)

    reported_sum = math.fsum(values) if is_cost else sum(values)
    summary: dict[str, Any] = {
        "total": reported_sum if entries and not missing_in else None,
        "missing_in": missing_in,
    }
    if missing_in:
        summary["reported_sum"] = reported_sum if values else None
    return summary


def build_report(entries: list[dict], failed_requests: int, now: datetime | None = None) -> dict:
    labels = _request_labels(entries)
    fields = {
        name: _summarize_field(entries, labels, key, is_cost=(name == "cost_usd"))
        for name, key in FIELDS.items()
    }
    usage_complete = bool(entries) and all(not f["missing_in"] for f in fields.values())

    models = list(dict.fromkeys(e.get("model") for e in entries if e.get("model")))
    model: str | list[str] | None = models[0] if len(models) == 1 else (models or None)
    truncated_requests = sum(1 for e in entries if e.get("truncated") is True)

    notes = []
    if not entries:
        notes.append("No API requests were recorded for this interview.")
    elif not usage_complete:
        notes.append(MISSING_USAGE_NOTE)
    if truncated_requests:
        notes.append(TRUNCATED_NOTE)
    notes.append(FAILED_REQUESTS_NOTE)

    return {
        "created_at": (now or datetime.now().astimezone()).isoformat(timespec="seconds"),
        "model": model,
        "requests_recorded": len(entries),
        **fields,
        "usage_complete": usage_complete,
        "truncated_requests": truncated_requests,
        "failed_requests": failed_requests,
        "notes": notes,
    }


def build_failed_start_report(entry: dict, now: datetime | None = None) -> dict:
    """Build a report for one request whose interview never started.

    entry is a usage entry as recorded by the app (request, model, usage, truncated).
    """
    report = build_report([entry], failed_requests=0, now=now)
    report["notes"] = [FAILED_START_NOTE] + [
        note for note in report["notes"] if note != FAILED_REQUESTS_NOTE
    ]
    del report["failed_requests"]
    return {
        "report_type": "failed_start",
        "request": entry.get("request"),
        "truncated": entry.get("truncated") is True,
        **report,
    }


FAILED_START_PREFIX = "failed_start"


def _filename_part(text: str) -> str:
    """Make text safe for a filename: spaces and other unsafe characters become hyphens."""
    return re.sub(r"[^A-Za-z0-9-]+", "-", text).strip("-") or "unknown"


def report_filename_stem(job: str, level: str, when: datetime, prefix: str = "") -> str:
    """Return the report filename without extension: {job}_{level}_{date}_{time},
    e.g. Python-Developer_Junior_20261125_111538, optionally preceded by prefix."""
    stem = f"{_filename_part(job)}_{_filename_part(level)}_{when:%Y%m%d}_{when:%H%M%S}"
    return f"{prefix}_{stem}" if prefix else stem


def save_report(
    report: dict,
    job: str,
    level: str,
    directory: Path | None = None,
    prefix: str = "",
    now: datetime | None = None,
) -> Path:
    """Write the report to a new file named {job}_{level}_{date}_{time}.json and return its path.

    If that name is taken (two reports in the same second), _2, _3, ... is added.
    Files are opened in exclusive-create mode, so an existing report is never overwritten.
    """
    directory = directory or REPORTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stem = report_filename_stem(job, level, now or datetime.now(), prefix)
    for number in itertools.count(1):
        path = directory / (f"{stem}.json" if number == 1 else f"{stem}_{number}.json")
        try:
            with path.open("x", encoding="utf-8") as file:
                json.dump(report, file, indent=2)
                file.write("\n")
        except FileExistsError:
            continue
        return path
