"""Orchestrates the indexer end to end: run once over a folder of images,
save all artifacts to disk (FAISS index + per-image attribute/scene/caption records).

Usage:
    from indexer.run_indexer import build_index
    build_index(image_dir="data/images", out_dir="data/index")

Keeps logic (this repo) separate from data (out_dir) -- the retriever only
ever reads the plain files written here, no coupling to the indexer's internals.
"""
import os
import json
import numpy as np
import faiss

from indexer.extract_attributes import extract_attributes
from indexer.scene_tagger import tag_scene
from indexer.caption_images import caption
from indexer.build_embeddings import embed_image, build_faiss_index
from indexer.style_tagger import tag_style

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def build_index(image_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    image_paths = sorted(
        os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.lower().endswith(IMAGE_EXTS)
    )
    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    records, embeddings = [], []
    for i, path in enumerate(image_paths):
        records.append({
            "id": i,
            "path": path,
            "garments": extract_attributes(path),
            **dict(zip(["scene", "scene_conf"], tag_scene(path))),
            **dict(zip(["style", "style_conf"], tag_style(path))),
            "caption": caption(path),
        })
        embeddings.append(embed_image(path))
        if (i + 1) % 25 == 0 or (i + 1) == len(image_paths):
            print(f"Indexed {i + 1}/{len(image_paths)}")

    index = build_faiss_index(np.stack(embeddings))
    faiss.write_index(index, os.path.join(out_dir, "images.faiss"))
    with open(os.path.join(out_dir, "records.json"), "w") as f:
        json.dump(records, f, indent=2)

    print(f"Done. Indexed {len(image_paths)} images -> {out_dir}")
    return records, index