"""Streamlit UI for the Blog Planning Agent.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from blog_agent import BLOGS_DIR, GROQ_MODEL, RUN_CONFIG, app, initial_state, safe_slug

st.set_page_config(page_title="Blog Planning Agent", page_icon="📝", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def as_dict(obj):
    """Pydantic model -> dict; dicts pass through."""
    if obj is None:
        return None
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


def progress_summary(state: dict) -> dict:
    plan = as_dict(state.get("plan"))
    return {
        "mode": state.get("mode") or "-",
        "needs_research": state.get("needs_research"),
        "queries": len(state.get("queries") or []),
        "evidence": len(state.get("evidence") or []),
        "tasks": len(plan["tasks"]) if plan else 0,
        "sections_done": len(state.get("sections") or []),
    }


def blog_title(md_text: str, fallback: str) -> str:
    for line in md_text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def past_blogs(limit: int = 50) -> list[Path]:
    return sorted(BLOGS_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]


def log(msg: str) -> None:
    st.session_state.setdefault("logs", []).append(msg)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Generate a new blog")
    topic = st.text_area("Topic", placeholder="e.g. How vector databases power RAG pipelines", height=110)
    as_of = st.date_input("As-of date", value=date.today())
    generate = st.button("Generate blog", type="primary", use_container_width=True)
    st.caption(f"Model: `{GROQ_MODEL}`")

    st.divider()
    st.header("Past blogs")
    files = past_blogs()
    if files:
        labels = {
            f"{blog_title(p.read_text(encoding='utf-8'), p.stem)}  ·  {p.name}": p for p in files
        }
        choice = st.radio("Saved blogs", list(labels), label_visibility="collapsed")
        if st.button("Load selected blog", use_container_width=True):
            path = labels[choice]
            st.session_state["last_out"] = {
                "plan": None,
                "evidence": [],
                "final": path.read_text(encoding="utf-8"),
                "output_path": str(path),
            }
    else:
        st.caption("No blogs yet - generate one!")


# ---------------------------------------------------------------------------
# Run the graph (streamed once; final state taken from the last 'values' chunk)
# ---------------------------------------------------------------------------
st.title("📝 Blog Planning Agent")
st.caption("Router → Research → Orchestrator → parallel Writers → Reducer, powered by LangGraph + Groq")

if generate:
    if not topic.strip():
        st.sidebar.error("Please enter a topic.")
    else:
        st.session_state["logs"] = []
        inputs = initial_state(topic, as_of.isoformat())
        final_state = None
        with st.status("Running the agent…", expanded=True) as status:
            progress = st.empty()
            try:
                for mode, chunk in app.stream(inputs, config=RUN_CONFIG, stream_mode=["updates", "values"]):
                    if mode == "updates":
                        for node in chunk:
                            status.update(label=f"Running the agent… finished `{node}`")
                            log(f"[{node}] {json.dumps(chunk[node], default=str)[:1200]}")
                    else:
                        final_state = chunk
                        progress.json(progress_summary(chunk))
                status.update(label="Done ✅", state="complete", expanded=False)
            except Exception as exc:  # surface API / rate-limit errors in the UI
                status.update(label="Failed ❌", state="error")
                log(f"[error] {exc!r}")
                st.exception(exc)
        if final_state and final_state.get("final"):
            st.session_state["last_out"] = final_state


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
out = st.session_state.get("last_out")
if not out:
    st.info("Enter a topic in the sidebar and click **Generate blog**.")
    st.stop()

tab_plan, tab_evidence, tab_blog, tab_logs = st.tabs(["Plan", "Evidence", "Blog", "Logs"])

with tab_plan:
    plan = as_dict(out.get("plan"))
    if not plan:
        st.caption("No plan available (blog loaded from disk).")
    else:
        st.subheader(plan["blog_title"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Kind", plan.get("blog_kind", "-"))
        c2.metric("Mode", out.get("mode") or "-")
        c3.metric("Sections", len(plan["tasks"]))
        c4.metric("Target words", sum(t["target_words"] for t in plan["tasks"]))
        st.markdown(f"**Audience:** {plan['audience']}  \n**Tone:** {plan['tone']}")
        df = pd.DataFrame(
            [
                {
                    "id": t["id"],
                    "title": t["title"],
                    "target_words": t["target_words"],
                    "code": t["requires_code"],
                    "research": t["requires_research"],
                    "citations": t["requires_citations"],
                    "tags": ", ".join(t.get("tags", [])),
                }
                for t in plan["tasks"]
            ]
        )
        st.dataframe(df, hide_index=True, use_container_width=True)
        with st.expander("Task details (JSON)"):
            st.json(plan["tasks"])

with tab_evidence:
    evidence = [as_dict(e) for e in out.get("evidence") or []]
    if evidence:
        st.dataframe(
            pd.DataFrame(evidence)[["title", "published_at", "source", "url"]],
            hide_index=True,
            use_container_width=True,
            column_config={"url": st.column_config.LinkColumn("url")},
        )
    else:
        st.caption("No web research was used for this blog.")

with tab_blog:
    md_text = out.get("final", "")
    title = blog_title(md_text, "blog")
    if out.get("output_path"):
        st.caption(f"Saved to `{out['output_path']}`")
    st.download_button(
        "⬇️ Download Markdown",
        data=md_text,
        file_name=f"{safe_slug(title)}.md",
        mime="text/markdown",
    )
    st.divider()
    st.markdown(md_text)

with tab_logs:
    st.text_area("Run log", "\n\n".join(st.session_state.get("logs", [])[-80:]), height=420)
