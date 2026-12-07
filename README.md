# Blog Planning Agent

An agentic blog writer built with **LangGraph**, **Groq** and **Streamlit**. Give it a topic and it decides whether it needs fresh web research, plans the post, writes every section in parallel and saves the finished Markdown.

## How it works

```mermaid
flowchart LR
    S([Start]) --> R[router]
    R -- needs research --> RS[research]
    R -- evergreen topic --> O[orchestrator]
    RS --> O
    O -- "one Send per section" --> W1[worker 1]
    O --> W2[worker 2]
    O --> WN[worker N]
    W1 --> RD[reducer]
    W2 --> RD
    WN --> RD
    RD --> E([blogs/*.md])
```

| Node | Responsibility |
|---|---|
| `router` | Picks a mode: `closed_book` (evergreen), `hybrid` (needs current examples) or `open_book` (news / "latest"), and writes search queries when needed. |
| `research` | Searches the web (DuckDuckGo by default, Tavily if `TAVILY_API_KEY` is set) and condenses the hits into an evidence pack with dates and URLs. |
| `orchestrator` | Produces a structured plan: title, audience, tone, blog kind and 5-9 section tasks (goal, bullets, target words, flags for code and citations). |
| `worker` | Writes one Markdown section per task, in parallel (LangGraph `Send` map-reduce). Only cites URLs from the evidence pack. |
| `reducer` | Sorts the sections, adds the title and saves the post to `blogs/`. |

## Setup

```bash
git clone https://github.com/Gopal090/Blog-planning-agent.git
cd Blog-planning-agent
python -m venv .venv && .venv\Scripts\activate    # Windows (use source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env                                # then put your GROQ_API_KEY in .env
```

## Run

Web UI:

```bash
streamlit run app.py
```

Command line:

```bash
python main.py "How vector databases power RAG"
python main.py "Latest AI model releases this week" --as-of 2026-12-07
```

Generated posts are written to `blogs/`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | - | Required. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Any Groq model that supports JSON-schema output. |
| `MAX_CONCURRENCY` | `2` | Parallel section writers. Lower it on the free tier if you hit rate limits; the agent also waits and retries automatically on HTTP 429. |
| `TAVILY_API_KEY` | - | Optional. Switches research from DuckDuckGo to Tavily. |

## Project layout

```
blog_agent.py   LangGraph pipeline (schemas, nodes, graph)
app.py          Streamlit UI (plan, evidence, blog preview, logs)
main.py         CLI entry point
blogs/          generated posts
```

## Notes

- For `open_book` topics the writers are told not to state facts that are missing from the evidence. Search results can still be thin, so check news-style posts before publishing.
- The graph streams once per run, so each blog costs one pass of LLM and search calls.
