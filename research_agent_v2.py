"""
Research Agent v2 (LangGraph)

Flow:
    plan -> search -> review --(gaps found)--> search   (loop, max N times)
                         \\--(sufficient)-----> write -> END

Setup:
    pip install langgraph langchain-anthropic tavily-python pydantic
    export ANTHROPIC_API_KEY="..."
    export TAVILY_API_KEY="..."

Run:
    python research_agent_v2.py "Impact of AI agents on software jobs"
"""

import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from tavily import TavilyClient

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
MAX_ITERATIONS = 2      # max review -> search loops
RESULTS_PER_QUERY = 4
MIN_SCORE = 0.4         # drop low-relevance search results
MAX_SNIPPET_CHARS = 1200

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


# ---------------------------------------------------------------
# Structured outputs: the LLM must return data matching these schemas,
# so we never parse free text with string splitting.
# ---------------------------------------------------------------
class QueryPlan(BaseModel):
    queries: list[str] = Field(description="3 distinct, specific web search queries")


class Review(BaseModel):
    is_sufficient: bool = Field(description="True if sources cover the topic well")
    gaps: list[str] = Field(description="Missing angles or weak areas")
    follow_up_queries: list[str] = Field(description="Queries that would fill the gaps")


planner = llm.with_structured_output(QueryPlan)
reviewer = llm.with_structured_output(Review)


# ---------------------------------------------------------------
# State shared between all nodes
# ---------------------------------------------------------------
class State(TypedDict):
    topic: str
    queries: list[str]
    sources: list[dict]
    iteration: int
    review: Review | None
    report: str


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def search_one(query: str, retries: int = 3) -> list[dict]:
    """Run one search with exponential backoff. Returns [] if all retries fail."""
    for attempt in range(retries):
        try:
            return tavily.search(query=query, max_results=RESULTS_PER_QUERY)["results"]
        except Exception as e:
            print(f"[search] '{query}' failed (attempt {attempt + 1}): {e}")
            time.sleep(2 ** attempt)
    return []


# ---------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------
def plan_node(state: State) -> dict:
    """Turn the topic into diverse search queries."""
    plan = planner.invoke(
        f"Topic: {state['topic']}\n"
        "Create 3 search queries covering different angles "
        "(background, recent developments, criticism or risks)."
    )
    print(f"[plan] {plan.queries}")
    return {"queries": plan.queries}


def search_node(state: State) -> dict:
    """Search all queries in parallel, then merge, dedupe and filter results."""
    with ThreadPoolExecutor(max_workers=len(state["queries"])) as pool:
        batches = list(pool.map(search_one, state["queries"]))

    merged = {s["url"]: s for s in state["sources"]}  # url -> source (dedupes)
    for batch in batches:
        for item in batch:
            if item.get("score", 0) >= MIN_SCORE:
                merged.setdefault(item["url"], item)

    print(f"[search] {len(merged)} unique sources")
    return {"sources": list(merged.values())}


def review_node(state: State) -> dict:
    """Self-critique: are the sources enough, or should we search again?"""
    digest = "\n".join(
        f"- {s['title']}: {s['content'][:300]}" for s in state["sources"]
    )
    review = reviewer.invoke(
        f"Topic: {state['topic']}\n\nSources so far:\n{digest}\n\n"
        "Judge whether these sources are enough for a balanced, well-supported "
        "research report. If not, list gaps and 2-3 follow-up queries."
    )
    print(f"[review] sufficient={review.is_sufficient}, gaps={review.gaps}")
    return {
        "review": review,
        "queries": review.follow_up_queries,
        "iteration": state["iteration"] + 1,
    }


def route_after_review(state: State) -> str:
    """Conditional edge: loop back to search or move on to writing."""
    review = state["review"]
    done = (
        review.is_sufficient
        or not review.follow_up_queries
        or state["iteration"] >= MAX_ITERATIONS
    )
    return "write" if done else "search"


def write_node(state: State) -> dict:
    """Write a cited report using only the collected sources."""
    if not state["sources"]:
        return {"report": "No reliable sources were found for this topic."}

    context = "\n\n".join(
        f"[{i}] {s['title']}\n{s['content'][:MAX_SNIPPET_CHARS]}"
        for i, s in enumerate(state["sources"], start=1)
    )
    response = llm.invoke(
        f"Topic: {state['topic']}\n\nSources:\n{context}\n\n"
        "Write a concise research report with these sections:\n"
        "## Key findings (bullets, cite like [1])\n"
        "## Disagreements and uncertainty\n"
        "## Conclusion\n"
        "Use ONLY the sources above. Never invent facts or citations."
    )

    # List only the sources that were actually cited in the report
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", response.content)})
    refs = "\n".join(
        f"[{n}] {state['sources'][n - 1]['url']}"
        for n in cited
        if 1 <= n <= len(state["sources"])
    )
    return {"report": f"{response.content}\n\n## Sources\n{refs}"}


# ---------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------
graph = StateGraph(State)
graph.add_node("plan", plan_node)
graph.add_node("search", search_node)
graph.add_node("review", review_node)
graph.add_node("write", write_node)

graph.set_entry_point("plan")
graph.add_edge("plan", "search")
graph.add_edge("search", "review")
graph.add_conditional_edges("review", route_after_review, {"search": "search", "write": "write"})
graph.add_edge("write", END)

app = graph.compile()


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------
if __name__ == "__main__":
    topic = sys.argv[1] if len(sys.argv) > 1 else "Latest trends in agentic AI"
    result = app.invoke(
        {"topic": topic, "queries": [], "sources": [], "iteration": 0, "review": None, "report": ""}
    )
    print("\n" + result["report"])
