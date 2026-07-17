"""Orchestrates the full 3-stage cascade end to end.

query -> Stage 0 (parse) -> Stage 1 (dense recall) -> Stage 2 (attribute rerank)
      -> Stage 3 (VLM verify) -> top-k results
"""
import json
import faiss

from retriever.query_parser import parse_query
from retriever.dense_recall import dense_recall
from retriever.attribute_rerank import rerank
from retriever.vlm_verify import verify


def load_index(index_dir: str):
    index = faiss.read_index(f"{index_dir}/images.faiss")
    with open(f"{index_dir}/records.json") as f:
        records = json.load(f)
    return index, {r["id"]: r for r in records}


def search(query: str, index, records_by_id, top_k: int = 10):
    parsed = parse_query(query)
    stage1 = dense_recall(query, index, top_k=150)
    stage2 = rerank(stage1, records_by_id, parsed, top_k=30)
    stage3 = verify(stage2, records_by_id, query, top_k=top_k)
    return [{"path": records_by_id[i]["path"], "score": s} for i, s in stage3]
