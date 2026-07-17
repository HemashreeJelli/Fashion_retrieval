"""Runs the 5 evaluation queries through both the vanilla CLIP baseline and
the full 3-stage pipeline side by side, and saves results to a JSON file.
"""
import json

from retriever.search import load_index, search
from eval.baseline_clip import build_baseline_index, search_baseline

EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]


def run(index_dir: str, top_k: int = 5, out_path: str = "eval_results.json"):
    index, records_by_id = load_index(index_dir)
    image_paths = [r["path"] for r in records_by_id.values()]
    baseline_index = build_baseline_index(image_paths)

    results = {}
    for query in EVAL_QUERIES:
        pipeline_results = search(query, index, records_by_id, top_k=top_k)
        baseline_results = search_baseline(query, baseline_index, image_paths, top_k=top_k)
        results[query] = {"pipeline": pipeline_results, "baseline_clip": baseline_results}

        print(f"\nQuery: {query}")
        print("  Pipeline top result:", pipeline_results[0]["path"] if pipeline_results else None)
        print("  Baseline top result:", baseline_results[0]["path"] if baseline_results else None)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results -> {out_path}")
    return results
