"""Tiny reproducible retrieval evaluation; synthetic policies, not a production benchmark."""
import json
import time
from pathlib import Path
from rag import Retriever, load_documents

CASES = [
    ("When can unused products be returned?", "policy.md"),
    ("Where are refunds issued?", "policy.md"),
    ("How long does domestic shipping take?", "shipping.md"),
    ("Which orders qualify for free standard delivery?", "shipping.md"),
]


def main():
    index = Retriever(load_documents(Path(__file__).parent / "examples"))
    started = time.perf_counter()
    results = []
    for question, expected in CASES:
        found = index.search(question, 1)
        actual = found[0][0].source if found else None
        results.append({"question": question, "expected": expected, "retrieved": actual, "hit": expected == actual})
    print(json.dumps({"cases": results, "recall_at_1": sum(r["hit"] for r in results) / len(results),
                      "total_query_ms": round((time.perf_counter() - started) * 1000, 3)}, indent=2))


if __name__ == "__main__":
    main()
