"""
Document Q&A Agent v2 (Hybrid RAG + Reranking + LangGraph)

Retrieval pipeline:
    vector search (semantic) --+
                               +--> Reciprocal Rank Fusion --> cross-encoder rerank --> top-k
    BM25 search (keywords) ----+

Agent flow:
    retrieve --(best rerank score high enough)--> answer -> END
             \--(low score, first time)---------> rewrite -> retrieve
             \--(low score, after retry)--------> no_answer -> END

Setup:
    pip install langgraph langchain-anthropic langchain-chroma langchain-community \
                langchain-huggingface langchain-text-splitters sentence-transformers \
                pypdf rank_bm25 pydantic
    export ANTHROPIC_API_KEY="..."

Usage:
    python rag_agent_v2.py ingest ./pdfs
    python rag_agent_v2.py ask "What is the notice period?" --verbose
    python rag_agent_v2.py ask                 # chat mode
"""

import argparse
import functools
import hashlib
import time
from pathlib import Path
from typing import TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
DB_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
FETCH_K = 20                # candidates pulled from each retriever
TOP_K = 5                   # passages given to the LLM
RELEVANCE_THRESHOLD = 0.0   # cross-encoder score; tune this on your eval set
MAX_REWRITES = 1

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
vectorstore = Chroma(
    collection_name="docs", embedding_function=embeddings, persist_directory=DB_DIR
)


# ---------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------
def chunk_id(doc: Document) -> str:
    """Stable id from content + location, so re-ingesting never duplicates."""
    raw = f"{doc.metadata['source']}|{doc.metadata['page']}|{doc.page_content}"
    return hashlib.sha1(raw.encode()).hexdigest()


def ingest(folder: str) -> None:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    total = 0
    for pdf in sorted(Path(folder).glob("*.pdf")):
        chunks = splitter.split_documents(PyPDFLoader(str(pdf)).load())
        for c in chunks:
            c.metadata = {"source": pdf.name, "page": c.metadata.get("page", 0) + 1}
        vectorstore.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
        total += len(chunks)
        print(f"[ingest] {pdf.name}: {len(chunks)} chunks")
    print(f"[ingest] done, {total} chunks")


# ---------------------------------------------------------------
# Retrieval: vector + BM25 -> RRF -> rerank
# ---------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def get_bm25() -> BM25Retriever:
    """Build the keyword index from everything stored in Chroma."""
    data = vectorstore.get()
    if not data["documents"]:
        raise RuntimeError("Vector store is empty. Run the ingest command first.")
    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    retriever = BM25Retriever.from_documents(docs)
    retriever.k = FETCH_K
    return retriever


@functools.lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL)


def reciprocal_rank_fusion(rank_lists: list[list[Document]], k: int = 60) -> list[Document]:
    """Merge several ranked lists. A doc ranked high in any list scores high."""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranked in rank_lists:
        for rank, doc in enumerate(ranked):
            key = chunk_id(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            docs[key] = doc
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]


def rerank(query: str, docs: list[Document], top_k: int) -> list[Document]:
    """Score every (query, passage) pair jointly: slower but far more accurate."""
    scores = get_reranker().predict([(query, d.page_content) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)[:top_k]
    for doc, score in ranked:
        doc.metadata["rerank_score"] = float(score)
    return [doc for doc, _ in ranked]


def retrieve(query: str, mode: str = "hybrid_rerank", top_k: int = TOP_K) -> list[Document]:
    """mode: 'vector' | 'hybrid' | 'hybrid_rerank' (modes exist for ablation tests)."""
    vector_hits = vectorstore.similarity_search(query, k=FETCH_K)
    if mode == "vector":
        return vector_hits[:top_k]

    fused = reciprocal_rank_fusion([vector_hits, get_bm25().invoke(query)])[:FETCH_K]
    if mode == "hybrid":
        return fused[:top_k]
    return rerank(query, fused, top_k)


# ---------------------------------------------------------------
# Agent
# ---------------------------------------------------------------
class Answer(BaseModel):
    answerable: bool = Field(description="False if the passages do not contain the answer")
    answer: str = Field(description="Answer with inline citations like [1]")
    used_passages: list[int] = Field(description="Numbers of the passages actually used")


answerer = llm.with_structured_output(Answer)


class State(TypedDict):
    question: str
    search_query: str
    docs: list[Document]
    rewrites: int
    answer: str
    refused: bool
    used: list[Document]
    trace: dict[str, float]   # seconds spent per step


def timed(fn):
    """Record how long each node takes (simple observability)."""
    @functools.wraps(fn)
    def wrapper(state: State) -> dict:
        start = time.perf_counter()
        out = fn(state)
        trace = dict(state["trace"])
        trace[fn.__name__] = round(trace.get(fn.__name__, 0.0) + time.perf_counter() - start, 3)
        return {**out, "trace": trace}
    return wrapper


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata['source']}, p.{d.metadata['page']})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


@timed
def retrieve_node(state: State) -> dict:
    return {"docs": retrieve(state["search_query"])}


@timed
def rewrite_node(state: State) -> dict:
    """Rewrite the query in the wording the documents are likely to use."""
    new_query = llm.invoke(
        f"Question: {state['question']}\nFailed search query: {state['search_query']}\n"
        "Write a better search query using synonyms and formal document wording. "
        "Return ONLY the query."
    ).content.strip()
    return {"search_query": new_query, "rewrites": state["rewrites"] + 1}


@timed
def answer_node(state: State) -> dict:
    result = answerer.invoke(
        f"Question: {state['question']}\n\nPassages:\n{format_context(state['docs'])}\n\n"
        "Answer using ONLY the passages and cite them inline like [1]. "
        "If they do not contain the answer, set answerable to false."
    )
    if not result.answerable:
        return {"answer": "I could not find this in your documents.", "refused": True, "used": []}

    numbers = [n for n in dict.fromkeys(result.used_passages) if 1 <= n <= len(state["docs"])]
    refs = "\n".join(
        f"[{n}] {state['docs'][n - 1].metadata['source']}, page {state['docs'][n - 1].metadata['page']}"
        for n in numbers
    )
    return {
        "answer": f"{result.answer}\n\nSources:\n{refs}",
        "refused": False,
        "used": [state["docs"][n - 1] for n in numbers],
    }


@timed
def no_answer_node(state: State) -> dict:
    return {"answer": "I could not find this in your documents.", "refused": True, "used": []}


def route_after_retrieve(state: State) -> str:
    """Cheap relevance gate: use the reranker score instead of an extra LLM call."""
    best = state["docs"][0].metadata.get("rerank_score", float("-inf")) if state["docs"] else float("-inf")
    if best >= RELEVANCE_THRESHOLD:
        return "answer"
    return "rewrite" if state["rewrites"] < MAX_REWRITES else "no_answer"


graph = StateGraph(State)
graph.add_node("retrieve", retrieve_node)
graph.add_node("rewrite", rewrite_node)
graph.add_node("answer", answer_node)
graph.add_node("no_answer", no_answer_node)
graph.set_entry_point("retrieve")
graph.add_conditional_edges(
    "retrieve",
    route_after_retrieve,
    {"answer": "answer", "rewrite": "rewrite", "no_answer": "no_answer"},
)
graph.add_edge("rewrite", "retrieve")
graph.add_edge("answer", END)
graph.add_edge("no_answer", END)
app = graph.compile()


def ask(question: str) -> dict:
    """Run the agent. Returns answer, refused flag, used passages and timing trace."""
    return app.invoke(
        {
            "question": question,
            "search_query": question,
            "docs": [],
            "rewrites": 0,
            "answer": "",
            "refused": False,
            "used": [],
            "trace": {},
        }
    )


# ---------------------------------------------------------------
# CLI
# ---------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Q&A agent v2")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest").add_argument("folder")
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question", nargs="?")
    p_ask.add_argument("--verbose", action="store_true", help="show per-step latency")
    args = parser.parse_args()

    def run(q: str) -> None:
        result = ask(q)
        print("\n" + result["answer"])
        if args.verbose:
            print(f"\n[trace] {result['trace']}")

    if args.command == "ingest":
        ingest(args.folder)
    elif args.question:
        run(args.question)
    else:
        print("Chat mode. Type 'exit' to quit.")
        while (q := input("\nYou: ").strip()).lower() != "exit":
            if q:
                run(q)
