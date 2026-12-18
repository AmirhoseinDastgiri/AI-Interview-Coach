import sys

import streamlit as st

import usage_report
from config import ALLOWED_MODELS, default_allowed_model, load_settings, with_model
from openrouter_client import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    OpenRouterError,
    TruncatedEmptyReplyError,
    complete_with_usage,
)
from practice_with_knowledge import build_messages as build_question_messages
from prompts import FINAL_SUMMARY_INSTRUCTION, build_system_prompt
from retrieve_knowledge import KNOWLEDGE_FILE, best_section, load_sections

JOBS = ["Python Developer", "Backend Developer", "Data Analyst", "AI Engineer"]
LEVELS = ["Junior", "Mid-level", "Senior"]
MAX_ANSWERS = 5
# Opening question for roles without a knowledge-based (RAG) opening question.
DEFAULT_OPENING_QUESTION = "Tell me about a project or experience relevant to a {job} role."
KNOWLEDGE_JOB = "AI Engineer"  # only this role uses a topic and the knowledge file
TRUNCATED_WARNING = (
    "This reply was cut off by the Max output tokens limit ({limit}). "
    "To get complete replies, start a new interview with a higher limit."
)


def usage_entry(request: str, model: str, usage, truncated: bool) -> dict:
    return {"request": request, "model": model, "usage": usage, "truncated": truncated}


def generate_opening_question(
    topic: str, level: str, settings, temperature: float, max_tokens: int
) -> tuple[dict | None, str]:
    """Retrieve the best knowledge section for the topic and generate an opening question.

    Return ({"question", "source", "usage", "model", "truncated"}, "") on success, or
    (None, user-facing error message).

    If the token limit is reached before any text is produced, no interview starts, so
    that request's usage is saved as a separate local failed-start report.
    """
    if not topic:
        return None, "Please enter a topic before starting the interview."

    try:
        sections = load_sections(KNOWLEDGE_FILE)
    except OSError:
        return None, "The knowledge file could not be read. The interview was not started."

    match = best_section(topic, sections)
    if match is None:
        return None, (
            f'No knowledge section matches "{topic}". '
            "Try a different topic. The interview was not started."
        )

    heading, body, _ = match
    try:
        with st.spinner("Generating the opening question..."):
            result = complete_with_usage(
                build_question_messages(heading, body), settings, temperature, max_tokens
            )
    except TruncatedEmptyReplyError as error:
        save_failed_start_report(
            usage_entry("opening_question", settings.model, error.usage, truncated=True),
            KNOWLEDGE_JOB,
            level,
        )
        return None, (
            f"{error} The opening question could not be generated, so the interview was "
            "not started. Try a higher Max output tokens limit."
        )
    except OpenRouterError as error:
        # OpenRouterError messages are already sanitized and never include the API key.
        return None, f"{error} The opening question could not be generated, so the interview was not started."

    return {
        "question": result.text,
        "source": heading,
        "usage": result.usage,
        "model": settings.model,
        "truncated": result.truncated,
    }, ""


def save_usage_report(interview: dict) -> None:
    """Save the finished interview's usage report locally. Never shown in the UI."""
    report = usage_report.build_report(interview["usage"], interview["failed_requests"])
    _write_report(report, interview["job"], interview["level"])


def save_failed_start_report(entry: dict, job: str, level: str) -> None:
    """Save the usage of a request whose interview never started. Never shown in the UI."""
    _write_report(
        usage_report.build_failed_start_report(entry), job, level,
        prefix=usage_report.FAILED_START_PREFIX,
    )


def _write_report(report: dict, job: str, level: str, prefix: str = "") -> None:
    try:
        path = usage_report.save_report(report, job, level, prefix=prefix)
    except OSError as error:
        print(f"Could not save the usage report: {error}", file=sys.stderr)
    else:
        print(f"Usage report saved to {path}", file=sys.stderr)

st.set_page_config(page_title="AI Interview Coach", page_icon=":material/record_voice_over:")

if "interview" not in st.session_state:
    st.session_state.interview = None

active = st.session_state.interview is not None

st.title("AI Interview Coach", icon=":material/record_voice_over:")
st.caption(
    "Practice a mock job interview with feedback after each answer. "
    f"The interview ends with a summary after {MAX_ANSWERS} answers."
)

setup = st.container(border=True)
setup.subheader("Interview setup", icon=":material/work:")
job_column, level_column = setup.columns(2)
job = job_column.selectbox("Job role", JOBS, disabled=active)
level = level_column.selectbox("Level", LEVELS, disabled=active)
topic = ""
if job == KNOWLEDGE_JOB:
    topic = setup.text_input("Interview topic", disabled=active).strip()

# The model and temperature are fixed for the whole interview: during one, the
# controls are disabled and show the interview's stored values, which every
# request uses.
if active:
    shown_model = st.session_state.interview["model"]
    shown_temperature = st.session_state.interview["temperature"]
    shown_max_tokens = st.session_state.interview["max_tokens"]
else:
    shown_model = default_allowed_model(load_settings())
    shown_temperature = DEFAULT_TEMPERATURE
    shown_max_tokens = DEFAULT_MAX_TOKENS
with setup.expander("Developer settings", expanded=False, icon=":material/tune:"):
    model = st.selectbox(
        "Model", ALLOWED_MODELS, index=ALLOWED_MODELS.index(shown_model), disabled=active
    )
    # round() removes float noise from the slider steps (e.g. 0.7000000000000001).
    temperature = round(
        st.slider(
            "Temperature", min_value=0.0, max_value=1.0, value=shown_temperature,
            step=0.1, disabled=active,
        ),
        1,
    )
    max_tokens = int(
        st.number_input(
            "Max output tokens", min_value=100, max_value=2000, value=shown_max_tokens,
            step=50, disabled=active,
            help="Limits how much text the model can generate in each reply. "
            "Low values may cut replies off before they finish.",
        )
    )

if setup.button(
    "Start Interview", type="primary", icon=":material/play_arrow:", disabled=active
):
    # "usage" keeps the API usage of each successful request in this interview,
    # exactly as returned (None if absent), including requests stopped by the token
    # limit before producing text; "failed_requests" counts other requests that
    # raised an error, whose usage is unknown. Neither is shown or sent to the model,
    # and both are discarded with the interview dict when a new interview starts.
    # "truncated_messages" holds the positions of replies cut off by the token limit.
    interview = {
        "job": job,
        "level": level,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": [],
        "failed_requests": 0,
        "truncated_messages": [],
    }
    opening_question = DEFAULT_OPENING_QUESTION.format(job=job)
    start_error = ""

    if job == KNOWLEDGE_JOB:
        generated, start_error = generate_opening_question(
            topic, level, with_model(load_settings(), model), temperature, max_tokens
        )
        if generated:
            opening_question = generated["question"]
            interview["topic"] = topic
            interview["source"] = generated["source"]
            interview["usage"].append(
                usage_entry(
                    "opening_question", generated["model"], generated["usage"],
                    generated["truncated"],
                )
            )
            if generated["truncated"]:
                interview["truncated_messages"].append(0)

    if start_error:
        st.error(start_error)
    else:
        interview["messages"] = [{"role": "assistant", "content": opening_question}]
        st.session_state.interview = interview
        st.rerun()

if active:
    interview = st.session_state.interview
    answer_count = sum(1 for m in interview["messages"] if m["role"] == "user")
    completed = answer_count >= MAX_ANSWERS

    with st.container(border=True):
        st.markdown(f"**Job:** {interview['job']} · **Level:** {interview['level']}")
        if "topic" in interview:
            st.markdown(f"**Topic:** {interview['topic']} (source: {interview['source']})")
        st.progress(
            answer_count / MAX_ANSWERS, text=f"Answers: {answer_count} of {MAX_ANSWERS}"
        )
        if st.button("New Interview", icon=":material/restart_alt:"):
            st.session_state.interview = None
            st.rerun()

    for position, message in enumerate(interview["messages"]):
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if position in interview["truncated_messages"]:
                st.warning(TRUNCATED_WARNING.format(limit=interview["max_tokens"]))

    if completed:
        st.success("Interview completed", icon=":material/check_circle:")
        answer = None
    else:
        answer = st.chat_input("Your answer")

    if answer is not None:
        if answer.strip():
            user_message = {"role": "user", "content": answer.strip()}
            candidate_history = interview["messages"] + [user_message]
            api_messages = [
                {
                    "role": "system",
                    "content": build_system_prompt(interview["job"], interview["level"]),
                }
            ] + candidate_history
            is_final = answer_count + 1 == MAX_ANSWERS
            if is_final:
                api_messages.append({"role": "system", "content": FINAL_SUMMARY_INSTRUCTION})

            settings = with_model(load_settings(), interview["model"])
            request = "final_summary" if is_final else "reply"
            try:
                with st.spinner("Thinking..."):
                    result = complete_with_usage(
                        api_messages, settings, interview["temperature"], interview["max_tokens"]
                    )
            except OpenRouterError as error:
                if isinstance(error, TruncatedEmptyReplyError):
                    # The request succeeded and its usage is known, so record it once
                    # as a truncated request rather than as a failed one.
                    interview["usage"].append(
                        usage_entry(request, settings.model, error.usage, truncated=True)
                    )
                    st.error(
                        f"The Max output tokens limit ({interview['max_tokens']}) was reached "
                        "before any reply text was produced. A new interview with a higher "
                        "limit may avoid this."
                    )
                else:
                    interview["failed_requests"] += 1
                    st.error(str(error))
                st.caption(
                            "No reply was received. Your answer was not saved to the chat. "
                            "Copy it to retry; retrying may incur another charge:"
                            )
                st.text(user_message["content"])
            else:
                interview["messages"].append(user_message)
                interview["messages"].append({"role": "assistant", "content": result.text})
                if result.truncated:
                    interview["truncated_messages"].append(len(interview["messages"]) - 1)
                interview["usage"].append(
                    usage_entry(request, settings.model, result.usage, result.truncated)
                )
                if is_final:
                    save_usage_report(interview)
                st.rerun()
        else:
            st.warning("Please type an answer before sending.")
