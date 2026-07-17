"""Stage 1 backbone: FashionCLIP embeddings + FAISS index.

FashionCLIP is used instead of vanilla CLIP because it is contrastively pretrained on
fashion product image-text pairs, which improves understanding of style and formality language
(such as "casual" or "business").
"""
import numpy as np
import torch
import faiss
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

_MODEL_NAME = "patrickjohncyh/fashion-clip"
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


def embed_image(image_path: str) -> np.ndarray:
    model, processor = _load()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        vision_out = model.vision_model(pixel_values=inputs["pixel_values"])
        feat = model.visual_projection(vision_out.pooler_output)
    feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()[0]


def embed_text(query: str) -> np.ndarray:
    model, processor = _load()
    inputs = processor(text=[query], return_tensors="pt", padding=True)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        text_out = model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        feat = model.text_projection(text_out.pooler_output)
    feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()[0]


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Flat index suitable for smaller datasets. Can be swapped for IndexIVFPQ or HNSW
    at scale without changing the overall architecture."""
    index = faiss.IndexFlatIP(embeddings.shape[1])  # cosine sim (vectors are L2-normalized)
    index.add(embeddings.astype("float32"))
    return index
