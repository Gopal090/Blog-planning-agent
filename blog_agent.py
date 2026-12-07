"""Blog Planning Agent - LangGraph backend.

Pipeline:
    router -> (research) -> orchestrator -> worker x N (parallel) -> reducer

* router       decides whether the topic needs fresh web research
* research     searches the web (Tavily if configured, else DuckDuckGo) and
               condenses results into an evidence pack
* orchestrator plans the blog: title, audience, tone and 5-9 section tasks
* worker       writes one markdown section per task (fanned out with Send)
* reducer      orders the sections, stitches the final blog and saves it
"""

from __future__ import annotations

import operator
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, List, Literal, Optional, TypedDict, cast

from dotenv import load_dotenv
from groq import RateLimitError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
BLOGS_DIR = BASE_DIR / "blogs"
BLOGS_DIR.mkdir(exist_ok=True)

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "2"))

_llm_kwargs: dict[str, Any] = {"reasoning_effort": "low"} if GROQ_MODEL.startswith("openai/gpt-oss") else {}
llm = ChatGroq(model=GROQ_MODEL, temperature=0.3, max_retries=2, **_llm_kwargs)


def call_llm(runnable, messages, attempts: int = 8):
    """Invoke with patience for Groq free-tier rate limits (HTTP 429)."""
    for attempt in range(attempts):
        try:
            return runnable.invoke(messages)
        except RateLimitError as exc:
            if attempt == attempts - 1:
                raise
            m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
            wait = (int(m[1] or 0) * 60 + float(m[2]) + 1) if m else 10 * (attempt + 1)
            print(f"[rate-limit] waiting {wait:.1f}s before retrying")
            time.sleep(min(wait, 90))


def ask(schema, messages):
    """Structured call: returns an instance of `schema` (Groq JSON-schema mode)."""
    return cast(schema, call_llm(llm.with_structured_output(schema, method="json_schema"), messages))


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., description="3-6 concrete, non-overlapping points to cover.")
    target_words: int = Field(..., description="Target words for the section (120-550).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = Field(None, description="ISO date YYYY-MM-DD if reliably known, else null.")
    snippet: Optional[str] = None
    source: Optional[str] = None


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)


class State(TypedDict):
    topic: str
    as_of: str
    recency_days: int

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]

    # planning / writing
    plan: Optional[Plan]
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # output
    final: str
    output_path: str


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
ROUTER_SYSTEM = """You are the routing module of a technical blog planner.
Decide whether web research is needed BEFORE planning the blog.

Modes:
- closed_book (needs_research=false): evergreen concepts that do not change
  (algorithms, fundamentals, well-established techniques).
- hybrid (needs_research=true): mostly evergreen, but benefits from up-to-date
  examples, tools, libraries, model names or versions.
- open_book (needs_research=true): volatile topics - weekly news, "latest",
  releases, pricing, rankings, policy or regulation.

If research is needed:
- Produce 3-8 high-signal, specific search queries (no generic queries).
- For open_book topics, make queries reflect the recent window (mention the
  month/year of the as-of date where helpful).
If research is not needed, return an empty queries list."""

RECENCY_BY_MODE = {"open_book": 7, "hybrid": 45, "closed_book": 3650}


def router_node(state: State) -> dict:
    decision = ask(
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ]
    )
    needs_research = decision.needs_research and decision.mode != "closed_book"
    mode = decision.mode if needs_research else "closed_book"
    return {
        "needs_research": needs_research,
        "mode": mode,
        "queries": decision.queries[:8] if needs_research else [],
        "recency_days": RECENCY_BY_MODE[mode],
    }


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


# ---------------------------------------------------------------------------
# Research
# ---------------------------------------------------------------------------
def _tavily_search(query: str, max_results: int) -> List[dict]:
    from langchain_tavily import TavilySearch

    resp = TavilySearch(max_results=max_results).invoke({"query": query})
    out = []
    for r in resp.get("results", []) if isinstance(resp, dict) else []:
        out.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": (r.get("content") or "")[:500],
                "published_at": r.get("published_date"),
                "source": "tavily",
            }
        )
    return out


def _ddg_search(query: str, max_results: int, news: bool) -> List[dict]:
    from ddgs import DDGS

    ddgs = DDGS()
    results: List[dict] = []
    order = ("news", "text") if news else ("text", "news")
    for kind in order:
        try:
            raw = ddgs.news(query, max_results=max_results) if kind == "news" else ddgs.text(query, max_results=max_results)
        except Exception:
            raw = []
        for r in raw or []:
            results.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or r.get("href") or "",
                    "snippet": (r.get("body") or "")[:500],
                    "published_at": r.get("date"),
                    "source": r.get("source") or "duckduckgo",
                }
            )
        if results:
            break
    return results


def web_search(query: str, max_results: int = 5, news: bool = False) -> List[dict]:
    """Search the web. Uses Tavily when TAVILY_API_KEY is set, else DuckDuckGo."""
    if os.getenv("TAVILY_API_KEY"):
        try:
            return _tavily_search(query, max_results)
        except Exception as exc:
            print(f"[research] Tavily failed for {query!r}: {exc} - falling back to DuckDuckGo")
    return _ddg_search(query, max_results, news)


RESEARCH_SYSTEM = """You are a research synthesizer for a technical blog.
Given raw web search results, return a clean evidence pack.

Rules:
- Keep every item that has a real URL and is relevant to the topic
  (typically 8-16 items); drop only off-topic or duplicate results.
- Prefer authoritative sources: official docs/blogs, papers, reputable media.
- Normalize published_at to YYYY-MM-DD only when it can be reliably inferred
  from the result; otherwise set it to null. Do NOT guess dates.
- Keep snippets short (1-2 sentences) and factual.
- Remove duplicates (same URL or same story)."""


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")[:25]).date()
    except ValueError:
        pass
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", value)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
    return None


def research_node(state: State) -> dict:
    news = state["mode"] == "open_book"
    raw: List[dict] = []
    for q in state.get("queries", []):
        hits = web_search(q, max_results=5, news=news)
        print(f"[research] {len(hits):>2} results for {q!r}")
        raw.extend(hits)

    if not raw:
        return {"evidence": []}

    lines = [
        f"- title: {r['title']}\n  url: {r['url']}\n  date: {r['published_at']}\n  snippet: {r['snippet']}"
        for r in raw
        if r["url"]
    ]
    pack = ask(
        EvidencePack,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\nAs-of date: {state['as_of']}\n"
                    f"Recency window (days): {state['recency_days']}\n\n"
                    "Raw results:\n" + "\n".join(lines)
                )
            ),
        ]
    )

    by_url = {r["url"]: r for r in raw if r["url"]}
    items = list(pack.evidence)
    if len(items) < min(3, len(by_url)):
        # The synthesizer was too aggressive; fall back to the raw hits.
        keys = ("title", "url", "snippet", "published_at", "source")
        items = [EvidenceItem(**{k: r[k] for k in keys}) for r in by_url.values()]

    seen, evidence = set(), []
    for item in items:
        if not item.url or item.url in seen:
            continue
        seen.add(item.url)
        # Prefer the date reported by the search engine over the LLM's reading.
        raw_date = _parse_date((by_url.get(item.url) or {}).get("published_at"))
        item.published_at = raw_date.isoformat() if raw_date else item.published_at
        evidence.append(item)

    if state["mode"] == "open_book":
        # Drop items that are clearly older than the window; keep undated ones.
        cutoff = date.fromisoformat(state["as_of"]) - timedelta(days=state["recency_days"])
        evidence = [e for e in evidence if (d := _parse_date(e.published_at)) is None or d >= cutoff]

    return {"evidence": evidence}


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- 5-9 tasks (sections), ids starting at 1 in reading order.
- Each task has: a clear title, a one-sentence goal, 3-6 concrete bullets
  (no vague bullets like "Explain X"), and target_words between 120 and 550.
- Flow: hook/intro -> core concepts -> practical details/examples ->
  pitfalls/trade-offs -> wrap-up with takeaways.
- Set requires_code=true for sections that benefit from a minimal code example.
- Choose blog_kind, audience and tone that fit the topic.
- tags are short free-form labels.

Mode rules:
- closed_book: keep it evergreen; do not depend on recent facts.
- hybrid: use the evidence for up-to-date examples; mark those tasks
  requires_research=true and requires_citations=true.
- open_book: blog_kind must be "news_roundup"; no tutorials. Build sections
  around specific evidence items. Never name a product, model, company event,
  version or number that does not appear in the evidence. If evidence is thin,
  plan fewer sections and say so rather than inventing events."""


def format_evidence(evidence: List[EvidenceItem], limit: int) -> str:
    lines = []
    for e in evidence[:limit]:
        line = f"- {e.title} | {e.url} | {e.published_at or 'n/a'}"
        if e.snippet:
            line += f"\n  {e.snippet[:300]}"
        lines.append(line)
    return "\n".join(lines) or "(none)"


def orchestrator_node(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    ev_lines = format_evidence(state.get("evidence", []), 16)
    extra = '\nForce blog_kind="news_roundup".' if mode == "open_book" else ""

    plan = ask(
        Plan,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\nMode: {mode}\n"
                    f"As-of date: {state['as_of']} (recency window {state['recency_days']} days){extra}\n\n"
                    f"Evidence:\n{ev_lines}"
                )
            ),
        ]
    )
    if mode == "open_book":
        plan.blog_kind = "news_roundup"
    plan.tasks = sorted(plan.tasks, key=lambda t: t.id)
    return {"plan": plan}


def fanout(state: State) -> List[Send]:
    plan = state["plan"]
    evidence = [e.model_dump() for e in state.get("evidence", [])]
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "plan": plan.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "evidence": evidence,
            },
        )
        for task in plan.tasks
    ]


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
WORKER_SYSTEM = """You are a senior technical writer. Write ONE section of a blog post in Markdown.

Rules:
- Start with a level-2 heading: "## <Section Title>". Do not add any other H1/H2.
- Cover ALL bullets, in order. Stay within +/-15% of the target word count.
- Be concrete: examples, numbers, trade-offs. No filler, no generic intros.
- Stay in scope of the blog kind; a news_roundup must not drift into tutorials.
- If requires_code is true, include at least one minimal, correct code snippet
  in a fenced block with a language tag.
- Citations: only cite URLs listed under Evidence, formatted as ([Source](URL)).
  If requires_citations is true, cite evidence for factual claims.
- In open_book mode, do not state specific facts (dates, numbers, releases)
  that are not supported by the Evidence; write "Not found in provided sources."
  instead of guessing.
- Output only the section markdown."""


def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets = "\n".join(f"- {b}" for b in task.bullets)
    ev_lines = format_evidence(evidence, 20)
    outline = "\n".join(f"{t.id}. {t.title}" for t in plan.tasks)

    msg = f"""Blog title: {plan.blog_title}
Audience: {plan.audience}
Tone: {plan.tone}
Blog kind: {plan.blog_kind}
Constraints: {plan.constraints or 'none'}
Topic: {payload['topic']}
Mode: {payload['mode']} (as of {payload['as_of']})

Full outline (for context, write ONLY your section):
{outline}

Your section #{task.id}: {task.title}
Goal: {task.goal}
Target words: {task.target_words}
requires_code: {task.requires_code}
requires_citations: {task.requires_citations}
Bullets:
{bullets}

Evidence (ONLY cite these URLs):
{ev_lines}"""

    resp = call_llm(llm, [SystemMessage(content=WORKER_SYSTEM), HumanMessage(content=msg)])
    section_md = resp.content.strip()
    return {"sections": [(task.id, section_md)]}


# ---------------------------------------------------------------------------
# Reducer
# ---------------------------------------------------------------------------
def safe_slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9 _-]+", "", title.lower()).strip()
    return re.sub(r"[\s-]+", "_", slug)[:80] or "blog"


def reducer_node(state: State) -> dict:
    plan = state["plan"]
    ordered = [md for _, md in sorted(state.get("sections", []), key=lambda s: s[0])]
    final_md = f"# {plan.blog_title}\n\n" + "\n\n".join(ordered) + "\n"

    path = BLOGS_DIR / f"{safe_slug(plan.blog_title)}.md"
    if path.exists():
        path = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}.md")
    path.write_text(final_md, encoding="utf-8")
    return {"final": final_md, "output_path": str(path)}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(State)
    g.add_node("router", router_node)
    g.add_node("research", research_node)
    g.add_node("orchestrator", orchestrator_node)
    g.add_node("worker", worker_node)
    g.add_node("reducer", reducer_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
    g.add_edge("research", "orchestrator")
    g.add_conditional_edges("orchestrator", fanout, ["worker"])
    g.add_edge("worker", "reducer")
    g.add_edge("reducer", END)
    return g.compile()


app = build_graph()
RUN_CONFIG = {"max_concurrency": MAX_CONCURRENCY}


def initial_state(topic: str, as_of: Optional[str] = None) -> State:
    return {
        "topic": topic.strip(),
        "as_of": as_of or date.today().isoformat(),
        "recency_days": 7,
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "sections": [],
        "final": "",
        "output_path": "",
    }


def run(topic: str, as_of: Optional[str] = None) -> State:
    """Run the full pipeline and return the final state."""
    return app.invoke(initial_state(topic, as_of), config=RUN_CONFIG)
