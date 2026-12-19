"""
Evaluation harness for rag_agent_v2.py

Measures:
  1) Retrieval ablation: vector vs hybrid vs hybrid+rerank (Hit@5 and MRR)
  2) End-to-end: answer correctness, grounding, refusal accuracy, latency

Dataset: eval_set.json  (write 20-30 questions from YOUR documents)
[
  {"question": "What is the notice period?",
   "reference": "30 days written notice",
   "source": "contract.pdf", "pages": [4], "answerable": true},
  {"question": "Who won the 2022 World Cup?", "answerable": false}
]

Run:
    python evaluate_rag.py eval_set.json
"""

import json
import sys

from pydantic import BaseModel, Field

from rag_agent_v2 import ask, llm, retrieve

MODES = ["vector", "hybrid", "hybrid_rerank"]


class Verdict(BaseModel):
    correct: bool = Field(description="Answer agrees with the reference answer")
    grounded: bool = Field(description="Every claim in the answer is supported by the passages")


judge = llm.with_structured_output(Verdict)


def is_hit(doc, item: dict) -> bool:
    return doc.metadata["source"] == item["source"] and doc.metadata["page"] in item["pages"]


def retrieval_ablation(items: list[dict]) -> None:
    print("\n### Retrieval (Hit@5 / MRR)\n")
    print("| Mode | Hit@5 | MRR |\n|---|---|---|")
    for mode in MODES:
        hits, reciprocal = 0, 0.0
        for item in items:
            docs = retrieve(item["question"], mode)
            rank = next((i for i, d in enumerate(docs, 1) if is_hit(d, item)), None)
            if rank:
                hits += 1
                reciprocal += 1 / rank
        print(f"| {mode} | {hits / len(items):.2f} | {reciprocal / len(items):.2f} |")


def end_to_end(answerable: list[dict], unanswerable: list[dict]) -> None:
    correct = grounded = 0
    latencies = []
    for item in answerable:
        result = ask(item["question"])
        latencies.append(sum(result["trace"].values()))
        if result["refused"]:
            continue
        passages = "\n\n".join(d.page_content for d in result["used"])
        verdict = judge.invoke(
            f"Question: {item['question']}\nReference answer: {item['reference']}\n"
            f"Model answer: {result['answer']}\n\nPassages:\n{passages}"
        )
        correct += verdict.correct
        grounded += verdict.grounded

    refused = 0
    for item in unanswerable:
        result = ask(item["question"])
        latencies.append(sum(result["trace"].values()))
        refused += result["refused"]

    print("\n### End-to-end\n")
    print("| Metric | Score |\n|---|---|")
    if answerable:
        print(f"| Answer correctness | {correct / len(answerable):.2f} |")
        print(f"| Grounded (no hallucination) | {grounded / len(answerable):.2f} |")
    if unanswerable:
        print(f"| Correct refusals | {refused / len(unanswerable):.2f} |")
    print(f"| Avg latency (s) | {sum(latencies) / max(len(latencies), 1):.2f} |")


if __name__ == "__main__":
    dataset = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "eval_set.json"))
    answerable = [d for d in dataset if d["answerable"]]
    unanswerable = [d for d in dataset if not d["answerable"]]

    if answerable:
        retrieval_ablation(answerable)
    end_to_end(answerable, unanswerable)
