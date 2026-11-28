from dotenv import load_dotenv
load_dotenv()

import time
from typing import Literal

from ddgs import DDGS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()


class ClaimPlan(BaseModel):
    core_claim: str = Field(description="The single main factual claim to verify.")
    news_query: str = Field(description="Short 3-6 word search query for news sites.")
    reddit_query: str = Field(description="Short 3-5 word search query for Reddit.")


class VerificationVerdict(BaseModel):
    verdict: Literal[
        "Supported",
        "Contradicted",
        "Misleading / Out of Context",
        "Insufficient Evidence",
    ]
    confidence: Literal["Low", "Medium", "High"]
    reasoning: str = Field(
        description="How the news and Reddit results align with or contradict the claim."
    )
    key_sources: list[str] = Field(
        description="Relevant outlet names, thread context, or URLs found in the evidence."
    )


def _format(results: list[dict]) -> str:
    lines = []
    for r in results:
        title = r.get("title", "")
        body = r.get("body", "")
        url = r.get("url") or r.get("href", "")
        source = r.get("source", "")
        date = r.get("date", "")
        meta = " | ".join(x for x in (source, date) if x)
        lines.append(f"- {title} [{meta}]: {body} ({url})")
    return "\n".join(lines)


def ddg_search(
    query: str,
    kinds: tuple[str, ...] = ("news", "text"),
    max_results: int = 5,
    timelimit: str | None = None,
) -> str:
    """
    Search with ddgs directly. Never raises: returns a readable string instead,
    so one failed search can't crash the whole pipeline.
    Tries the full query, then progressively shorter versions of it.
    """
    words = query.split()
    candidates = [query]
    if len(words) > 4:
        candidates.append(" ".join(words[:4]))
    if len(words) > 3:
        candidates.append(" ".join(words[:3]))

    for q in candidates:
        for kind in kinds:
            try:
                with DDGS(timeout=20) as ddgs:
                    fn = ddgs.news if kind == "news" else ddgs.text
                    results = fn(
                        q,
                        region="us-en",
                        max_results=max_results,
                        timelimit=timelimit,
                    )
                if results:
                    return _format(results)
            except Exception as e:
                # "No results found." and timeouts both land here; just move on
                console.print(Text(f"  [search:{kind}] '{q}' -> {type(e).__name__}: {e}", style="yellow"))
            time.sleep(1.5)
    return "No results retrieved."


def build_verifier():
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

    plan_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Extract the main factual claim from the news text and create concise "
            "search queries for news sites and for Reddit. Keep queries short and "
            "focused on key entities and actions. Do not use quotes, operators, "
            "full sentences, or exact dates.",
        ),
        ("user", "{news_text}"),
    ])
    planner = plan_prompt | llm.with_structured_output(ClaimPlan)

    judge_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a careful fact-checking assistant. Compare the incoming news "
            "against the retrieved news and Reddit evidence.\n"
            "Rules:\n"
            "- Treat news results as primary evidence and Reddit as secondary "
            "context (watch out for rumors, jokes, or unverified comments).\n"
            "- Check for outdated or recycled stories presented as new.\n"
            "- If a search section says 'No results retrieved.', that means the "
            "search failed, not that the claim is false.\n"
            "- If evidence is weak, missing, or conflicting, choose "
            "'Insufficient Evidence'.",
        ),
        (
            "user",
            "Incoming News:\n{news_text}\n\n"
            "Extracted Claim:\n{core_claim}\n\n"
            "News Results:\n{news_results}\n\n"
            "Reddit Results:\n{reddit_results}",
        ),
    ])
    judge = judge_prompt | llm.with_structured_output(VerificationVerdict)

    def verify(news_text: str) -> VerificationVerdict:
        plan: ClaimPlan = planner.invoke({"news_text": news_text})
        console.print(f"[dim]Claim      :[/dim] {plan.core_claim}")
        console.print(f"[dim]News query :[/dim] {plan.news_query}")
        console.print(f"[dim]Reddit q   :[/dim] {plan.reddit_query}\n")

        news_results = ddg_search(plan.news_query, kinds=("news", "text"))
        reddit_results = ddg_search(
            f"site:reddit.com {plan.reddit_query}", kinds=("text",)
        )

        return judge.invoke({
            "news_text": news_text,
            "core_claim": plan.core_claim,
            "news_results": news_results,
            "reddit_results": reddit_results,
        })

    return verify


VERDICT_STYLE = {
    "Supported": ("green", "SUPPORTED"),
    "Contradicted": ("red", "CONTRADICTED"),
    "Misleading / Out of Context": ("yellow", "MISLEADING / OUT OF CONTEXT"),
    "Insufficient Evidence": ("grey62", "INSUFFICIENT EVIDENCE"),
}
CONFIDENCE_STYLE = {"Low": "red", "Medium": "yellow", "High": "green"}


def display_result(news_text: str, result: VerificationVerdict) -> None:
    color, label = VERDICT_STYLE.get(result.verdict, ("white", result.verdict.upper()))
    conf_color = CONFIDENCE_STYLE.get(result.confidence, "white")

    console.print()
    console.print(Panel(Text(news_text), title="News Checked", border_style="cyan", box=box.ROUNDED))

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold")
    summary.add_column()
    summary.add_row("Verdict", Text(label, style=f"bold {color}"))
    summary.add_row("Confidence", Text(result.confidence, style=f"bold {conf_color}"))
    console.print(Panel(summary, title="Result", border_style=color, box=box.ROUNDED))

    console.print(Panel(Text(result.reasoning), title="Reasoning", border_style="blue", box=box.ROUNDED))

    sources = Table.grid(padding=(0, 2))
    sources.add_column(justify="right", style="bold", no_wrap=True)
    sources.add_column(overflow="fold")
    if result.key_sources:
        for i, src in enumerate(result.key_sources, 1):
            sources.add_row(str(i), src)
    else:
        sources.add_row("-", "No sources listed")
    console.print(Panel(sources, title="Key Sources", border_style="magenta", box=box.ROUNDED))


if __name__ == "__main__":
    verify_news = build_verifier()
    sample_news = "US stocks set for weekly advance as battered AI shares hold their ground"
    with console.status("[bold cyan]Verifying claim...[/bold cyan]"):
        result = verify_news(sample_news)
    display_result(sample_news, result)
