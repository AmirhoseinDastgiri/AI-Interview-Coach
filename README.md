# AI Interview Coach

Practice a five-answer technical interview in English. Pick a role and seniority, answer one question at a time, and get feedback followed by a closing summary. For AI Engineer interviews, start with a topic such as **model evaluation** and see which local notes informed the opening question.

**Python 3.12 · Streamlit · OpenRouter · pytest**

## Try the search locally

Run `python offline_demo.py` from the repository root with Python alone. It searches nine Markdown sections, prints the best matches for two queries, then shows what happens when nothing matches. For an interactive search, run `python retrieve_knowledge.py`.

![Terminal output from the local search. Model evaluation scores 6, retrieval augmented generation scores 10, and zyxwvu has no match.](docs/walkthrough.gif)

[View the full output as a still image](docs/tool-output.png)

## Run an interview

Create a virtual environment using `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run the following command.

```sh
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` in the project root and set `OPENROUTER_API_KEY` locally. Leave `OPENROUTER_MODEL` blank for the default or choose a model listed in [config.py](config.py). Model availability and pricing depend on the provider.

```sh
python -m streamlit run app.py --server.address 127.0.0.1
```

Choose **Python Developer**, **Backend Developer**, **Data Analyst** or **AI Engineer**, then choose Junior, Mid-level or Senior. The developer settings let you adjust the model, temperature and output limit before starting. They stay fixed during an interview.

**Privacy and cost** — Live interviews send messages and, for topic-based openings, retrieved text to OpenRouter and its model providers. Requests can incur charges. Use fictional examples and keep credentials and confidential information out of your answers. Local usage reports in `reports/` are ignored by Git.

## How the opening question works

```mermaid
flowchart TD
    A[Role and level] --> B{AI Engineer?}
    B -->|Yes| C[Rank local Markdown sections by topic]
    C -->|No match| D[Ask for another topic]
    C -->|Match| E[Generate a question from the selected section]
    B -->|No| F[Use a role-specific starter]
    E --> G[Interview history in Streamlit session state]
    F --> G
    G --> H[OpenRouter feedback]
    H -->|Next question| G
    H -->|Five answers| I[Summary and local usage report]
```

Each matching term earns three points in a heading and one in the body. A tie goes to the first section. This makes [retrieval](retrieve_knowledge.py) easy to inspect, though paraphrases with no shared terms can be missed. Only the opening question uses this search. Later turns use the interview history. Model feedback may be inaccurate.

[Usage reporting](usage_report.py) tracks tokens, cost and truncated replies. If a provider omits a usage field, the report marks the missing requests and keeps partial sums separate from complete totals.

## Verify the behaviour

```sh
python -m pytest tests -q
```

The 77 tests cover the interview flow, prompt rules, client errors and usage accounting. They use mocked model calls and can run without an API key. They do not measure the quality of live coaching.

For optional **paid** experiments, [compare_prompts.py](compare_prompts.py) sends the same conversation to five prompt variants. [evaluate_response.py](evaluate_response.py) checks examples for language and question count. [evaluate_grounding_cases.py](evaluate_grounding_cases.py) also checks whether a question follows from its source.
