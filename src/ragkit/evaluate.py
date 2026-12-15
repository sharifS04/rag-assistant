"""Retrieval evaluation: hit@k and MRR against a labelled question set.

Usage:
    python -m ragkit.evaluate --docs docs --qa eval/qa.json --k 3
    python -m ragkit.evaluate --retriever embeddings   # compare against dense retrieval
"""

from __future__ import annotations

import argparse
import json

from .pipeline import RagPipeline


def evaluate(pipe: RagPipeline, qa: list[dict], k: int = 3) -> dict:
    """Each item: {"question": str, "source": filename, "must_contain": optional str}.

    A hit means the expected source appears in the top-k and (if given) the retrieved chunk
    from that source contains `must_contain` - so we check the right *passage*, not just the file.
    """
    hits, rr, misses = 0, 0.0, []
    for item in qa:
        results = pipe.retrieve(item["question"], k)
        rank = None
        for i, (chunk, _) in enumerate(results, 1):
            ok_source = chunk.source == item["source"]
            ok_text = item.get("must_contain", "").lower() in chunk.text.lower()
            if ok_source and ok_text:
                rank = i
                break
        if rank:
            hits += 1
            rr += 1 / rank
        else:
            misses.append(item["question"])
    n = len(qa)
    return {"n": n, f"hit@{k}": hits / n, "mrr": rr / n, "misses": misses}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", default="docs")
    p.add_argument("--qa", default="eval/qa.json")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--retriever", default="tfidf", choices=["tfidf", "embeddings"])
    a = p.parse_args()

    pipe = RagPipeline(retriever=a.retriever)
    pipe.index_directory(a.docs)
    qa = json.load(open(a.qa))
    print(json.dumps(evaluate(pipe, qa, a.k), indent=2))


if __name__ == "__main__":
    main()
