import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# config.py calls load_dotenv() at import time; block it so a real .env is never read.
with mock.patch("dotenv.load_dotenv"):
    import config  # noqa: E402

import openrouter_client  # noqa: E402
import pytest  # noqa: E402

SETTINGS = config.Settings(api_key="dummy-test-key", model=config.DEFAULT_MODEL)
MESSAGES = [{"role": "user", "content": "Hello"}]


def _fake_post():
    response = mock.Mock(ok=True)
    response.json.return_value = {"choices": [{"message": {"content": "Hi"}}]}
    return mock.patch("openrouter_client.requests.post", return_value=response)


def test_temperature_defaults_to_0_6():
    with _fake_post() as fake_post:
        openrouter_client.complete(MESSAGES, SETTINGS)
        openrouter_client.complete_with_usage(MESSAGES, SETTINGS)

    for call in fake_post.call_args_list:
        assert call.kwargs["json"]["temperature"] == 0.6


def test_custom_temperature_is_sent():
    with _fake_post() as fake_post:
        openrouter_client.complete(MESSAGES, SETTINGS, temperature=0.2)
        openrouter_client.complete_with_usage(MESSAGES, SETTINGS, 0.9)

    sent = [call.kwargs["json"]["temperature"] for call in fake_post.call_args_list]
    assert sent == [0.2, 0.9]


def test_max_tokens_defaults_to_500():
    with _fake_post() as fake_post:
        openrouter_client.complete(MESSAGES, SETTINGS)
        openrouter_client.complete_with_usage(MESSAGES, SETTINGS)

    for call in fake_post.call_args_list:
        assert call.kwargs["json"]["max_tokens"] == 500


def test_custom_max_tokens_is_sent():
    with _fake_post() as fake_post:
        openrouter_client.complete(MESSAGES, SETTINGS, max_tokens=150)
        openrouter_client.complete_with_usage(MESSAGES, SETTINGS, 0.6, 1200)

    sent = [call.kwargs["json"]["max_tokens"] for call in fake_post.call_args_list]
    assert sent == [150, 1200]


USAGE = {"prompt_tokens": 50, "completion_tokens": 500, "total_tokens": 550}


def _post_returning(choice, usage=USAGE):
    response = mock.Mock(ok=True)
    response.json.return_value = {"choices": [choice], "usage": usage}
    return mock.patch("openrouter_client.requests.post", return_value=response)


def test_length_finish_reason_marks_reply_truncated_and_keeps_text_and_usage():
    choice = {"message": {"content": "Partial reply"}, "finish_reason": "length"}
    with _post_returning(choice):
        result = openrouter_client.complete_with_usage(MESSAGES, SETTINGS)

    assert result == openrouter_client.Completion("Partial reply", USAGE, truncated=True)


@pytest.mark.parametrize("extra", [{"finish_reason": "stop"}, {}])
def test_other_or_missing_finish_reason_is_not_truncated(extra):
    choice = {"message": {"content": "Full reply"}, **extra}
    with _post_returning(choice):
        result = openrouter_client.complete_with_usage(MESSAGES, SETTINGS)

    assert result.truncated is False


@pytest.mark.parametrize("content", ["", "   ", None])
def test_empty_reply_at_token_limit_raises_with_usage(content):
    choice = {"message": {"content": content}, "finish_reason": "length"}
    with _post_returning(choice), pytest.raises(openrouter_client.TruncatedEmptyReplyError) as raised:
        openrouter_client.complete_with_usage(MESSAGES, SETTINGS)

    assert raised.value.usage == USAGE
    assert "Max output tokens limit" in str(raised.value)
    assert isinstance(raised.value, openrouter_client.OpenRouterError)


def test_empty_reply_without_token_limit_is_a_plain_error():
    choice = {"message": {"content": ""}, "finish_reason": "stop"}
    with _post_returning(choice), pytest.raises(openrouter_client.OpenRouterError) as raised:
        openrouter_client.complete_with_usage(MESSAGES, SETTINGS)

    assert not isinstance(raised.value, openrouter_client.TruncatedEmptyReplyError)
    assert str(raised.value) == "OpenRouter returned an empty response."
