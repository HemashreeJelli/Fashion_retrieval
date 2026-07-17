"""Vanilla CLIP baseline.
Kept deliberately separate from the FashionCLIP pipeline so the two can be
run side by side on the same evaluation queries."""
import numpy as np
import torch
import faiss
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

_MODEL_NAME = "openai/clip-vit-base-patch32"
_model = None
_processor = None


def _load():
    global _model, _processor
    if _model is None:
        _model = CLIPModel.from_pretrained(_MODEL_NAME).eval()
        _processor = CLIPProcessor.from_pretrained(_MODEL_NAME)
        if torch.cuda.is_available():
            _model = _model.to("cuda")
    return _model, _processor


def build_baseline_index(image_paths):
    model, processor = _load()
    embeddings = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            vision_out = model.vision_model(pixel_values=inputs["pixel_values"])
            feat = model.visual_projection(vision_out.pooler_output)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        embeddings.append(feat.cpu().numpy()[0])
    embeddings = np.stack(embeddings).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def search_baseline(query, index, image_paths, top_k=10):
    model, processor = _load()
    inputs = processor(text=[query], return_tensors="pt", padding=True)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        text_out = model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        feat = model.text_projection(text_out.pooler_output)
    feat = feat / feat.norm(dim=-1, keepdim=True)
    query_emb = feat.cpu().numpy().astype("float32")
    scores, ids = index.search(query_emb, top_k)
    return [{"path": image_paths[i], "score": float(s)} for i, s in zip(ids[0], scores[0])]
