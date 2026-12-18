import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import usage_report  # noqa: E402

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.25}
NOW = datetime(2026, 11, 24, 14, 0, tzinfo=timezone.utc)


def entry(request="reply", usage=USAGE, model="m/one"):
    return {"request": request, "model": model, "usage": usage}


def test_sums_complete_usage():
    report = usage_report.build_report(
        [entry("opening_question"), entry(), entry("final_summary")], failed_requests=0, now=NOW
    )
    assert report["created_at"] == "2026-11-24T14:00:00+00:00"
    assert report["model"] == "m/one"
    assert report["input_tokens"] == {"total": 30, "missing_in": []}
    assert report["output_tokens"] == {"total": 15, "missing_in": []}
    assert report["total_tokens"] == {"total": 45, "missing_in": []}
    assert report["cost_usd"] == {"total": 0.75, "missing_in": []}
    assert report["usage_complete"] is True


def test_missing_and_non_numeric_values_are_not_zero():
    entries = [
        entry(),
        entry(usage=None),
        entry(usage={**USAGE, "cost": None, "prompt_tokens": True}),
        entry(usage="unexpected"),
    ]
    report = usage_report.build_report(entries, failed_requests=2, now=NOW)

    assert report["input_tokens"] == {
        "total": None, "missing_in": ["reply #2", "reply #3", "reply #4"], "reported_sum": 10,
    }
    assert report["cost_usd"] == {
        "total": None, "missing_in": ["reply #2", "reply #3", "reply #4"], "reported_sum": 0.25,
    }
    assert report["usage_complete"] is False
    assert report["failed_requests"] == 2


def test_field_missing_everywhere_has_no_reported_sum():
    no_cost = {k: v for k, v in USAGE.items() if k != "cost"}
    report = usage_report.build_report([entry(usage=no_cost)] * 2, failed_requests=0, now=NOW)
    assert report["cost_usd"] == {
        "total": None, "missing_in": ["reply #1", "reply #2"], "reported_sum": None,
    }


def test_several_models_are_all_listed():
    report = usage_report.build_report(
        [entry(model="m/one"), entry(model="m/two"), entry(model="m/one")], 0, now=NOW
    )
    assert report["model"] == ["m/one", "m/two"]


def test_no_entries_gives_null_totals():
    report = usage_report.build_report([], failed_requests=0, now=NOW)
    assert report["input_tokens"] == {"total": None, "missing_in": []}
    assert report["usage_complete"] is False
    assert report["model"] is None


def test_save_report_names_file_job_level_date_time(tmp_path):
    report = usage_report.build_report([entry()], 0, now=NOW)
    when = datetime(2026, 11, 25, 11, 15, 38)

    path = usage_report.save_report(report, "Python Developer", "Junior", tmp_path, now=when)

    assert path == tmp_path / "Python-Developer_Junior_20261125_111538.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_save_report_never_overwrites_and_numbers_same_second_reports(tmp_path):
    when = datetime(2026, 11, 25, 11, 15, 38)

    first = usage_report.save_report({"n": 1}, "AI Engineer", "Mid-level", tmp_path, now=when)
    second = usage_report.save_report({"n": 2}, "AI Engineer", "Mid-level", tmp_path, now=when)
    third = usage_report.save_report({"n": 3}, "AI Engineer", "Mid-level", tmp_path, now=when)

    assert [p.name for p in (first, second, third)] == [
        "AI-Engineer_Mid-level_20261125_111538.json",
        "AI-Engineer_Mid-level_20261125_111538_2.json",
        "AI-Engineer_Mid-level_20261125_111538_3.json",
    ]
    assert json.loads(first.read_text(encoding="utf-8")) == {"n": 1}
    assert json.loads(third.read_text(encoding="utf-8")) == {"n": 3}


def test_truncated_requests_are_counted_with_a_note():
    entries = [
        {**entry("opening_question"), "truncated": True},
        {**entry(), "truncated": False},
        {**entry("final_summary"), "truncated": True},
    ]
    report = usage_report.build_report(entries, failed_requests=0, now=NOW)

    assert report["truncated_requests"] == 2
    assert usage_report.TRUNCATED_NOTE in report["notes"]
    # Truncated requests are recorded requests, not failed ones.
    assert report["requests_recorded"] == 3
    assert report["failed_requests"] == 0


def test_no_truncated_requests_gives_zero_and_no_note():
    report = usage_report.build_report([entry(), {**entry(), "truncated": False}], 0, now=NOW)

    assert report["truncated_requests"] == 0
    assert usage_report.TRUNCATED_NOTE not in report["notes"]


def test_failed_start_report_records_model_truncation_and_usage():
    failed = {**entry("opening_question", model="m/two"), "truncated": True}

    report = usage_report.build_failed_start_report(failed, now=NOW)

    assert report["report_type"] == "failed_start"
    assert report["request"] == "opening_question"
    assert report["model"] == "m/two"
    assert report["truncated"] is True
    assert report["truncated_requests"] == 1
    assert report["requests_recorded"] == 1
    assert report["input_tokens"] == {"total": 10, "missing_in": []}
    assert report["created_at"] == "2026-11-24T14:00:00+00:00"
    assert "failed_requests" not in report
    assert report["notes"][0] == usage_report.FAILED_START_NOTE
    assert usage_report.FAILED_REQUESTS_NOTE not in report["notes"]


def test_failed_start_report_with_missing_usage_is_flagged_not_zero():
    report = usage_report.build_failed_start_report(
        {**entry("opening_question", usage=None), "truncated": True}, now=NOW
    )
    assert report["input_tokens"] == {
        "total": None, "missing_in": ["opening_question"], "reported_sum": None,
    }
    assert usage_report.MISSING_USAGE_NOTE in report["notes"]


def test_failed_start_report_name_has_marker_then_template(tmp_path):
    when = datetime(2026, 11, 25, 11, 15, 38)

    path = usage_report.save_report(
        {"report_type": "failed_start"}, "AI Engineer", "Senior", tmp_path,
        prefix=usage_report.FAILED_START_PREFIX, now=when,
    )

    assert path.name == "failed_start_AI-Engineer_Senior_20261125_111538.json"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Data Analyst", "Data-Analyst"), ("Mid-level", "Mid-level"), ("C++ / Ops", "C-Ops"), ("", "unknown")],
)
def test_filename_parts_are_made_safe(text, expected):
    when = datetime(2026, 11, 25, 9, 5, 7)
    assert usage_report.report_filename_stem(text, "Junior", when) == f"{expected}_Junior_20261125_090507"
