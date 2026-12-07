# Blog Planning Agent

Give it a topic and it plans and writes a full blog post. Built with LangGraph, Groq and Streamlit.

**How it works:** router → research (only if needed) → planner → parallel section writers → final blog saved in `blogs/`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # add your GROQ_API_KEY
```

## Run

```bash
streamlit run app.py    # web UI
python main.py          # terminal, asks for a topic
```

## Files

- `blog_agent.py` – the LangGraph pipeline
- `app.py` – Streamlit UI
- `main.py` – terminal version
- `.env.example` – settings (Groq key required, Tavily key optional)
