"""Command-line entry point: python main.py "your topic" [--as-of YYYY-MM-DD]"""

import argparse

from blog_agent import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan and write a technical blog post.")
    parser.add_argument("topic", nargs="?", help="Blog topic (optional; you'll be asked if omitted)")
    parser.add_argument("--as-of", dest="as_of", default=None, help="Reference date (YYYY-MM-DD), default today")
    args = parser.parse_args()

    topic = args.topic or input("Enter the blog topic: ").strip()
    if not topic:
        parser.error("a topic is required")

    out = run(topic, args.as_of)
    plan = out["plan"]

    print(f"\nMode: {out['mode']}  |  research: {out['needs_research']}  |  evidence: {len(out.get('evidence', []))}")
    print(f"Title: {plan.blog_title}  ({plan.blog_kind}; {plan.audience}; {plan.tone})")
    for t in plan.tasks:
        print(f"  {t.id}. {t.title}  (~{t.target_words} words)")
    print(f"\nSaved to: {out['output_path']}")


if __name__ == "__main__":
    main()
