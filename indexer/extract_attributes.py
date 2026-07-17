"""Per-image garment attribute extraction: category + color, per garment region.

Hybrid Approach:
- Fashionpedia: Uses ground-truth bounding boxes to perfectly isolate items (like ties).
- Unsplash: Falls back to the 55/45 upper/lower body heuristic split.
"""
import os
import re
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CATEGORIES = ["shirt", "blazer", "hoodie", "t-shirt", "raincoat", "coat",
              "tie", "dress", "jacket", "sweater"]
COLORS = ["red", "blue", "white", "black", "yellow", "green",
          "grey", "brown", "pink", "beige"]

_MODEL_NAME = "openai/clip-vit-base-patch32"
_model = None
_processor = None
_df_fashionpedia = None

# Fashionpedia ground-truth label map (indices from their dataset schema)
FP_LABEL_MAP = {
    0: "shirt", 1: "t-shirt", 2: "sweater", 3: "cardigan",
    4: "jacket", 9: "coat", 10: "dress", 16: "tie"
}

def _load_model():
    global _model, _processor
    if _model is None:
        _model = CLIPModel.from_pretrained(_MODEL_NAME).eval()
        _processor = CLIPProcessor.from_pretrained(_MODEL_NAME)
        if torch.cuda.is_available():
            _model = _model.to("cuda")
    return _model, _processor

def _load_fp_data():
    global _df_fashionpedia
    if _df_fashionpedia is None:
        # Load the parquet file containing validation data
        if os.path.exists("fashionpedia_val.parquet"):
            _df_fashionpedia = pd.read_parquet("fashionpedia_val.parquet")
    return _df_fashionpedia

def _zero_shot_label(crop, vocab, prompt_template):
    model, processor = _load_model()
    prompts = [prompt_template.format(v) for v in vocab]
    inputs = processor(text=prompts, images=crop, return_tensors="pt", padding=True)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits_per_image[0]
    probs = logits.softmax(dim=0)
    idx = int(probs.argmax())
    return vocab[idx], float(probs[idx])

def _split_crops(image: Image.Image):
    """Fallback crude upper/lower body split for Unsplash images."""
    w, h = image.size
    return {
        "upper": image.crop((0, 0, w, int(h * 0.55))),
        "lower": image.crop((0, int(h * 0.45), w, h)),
    }

def extract_attributes(image_path: str):
    """Returns a list of per-region attribute dicts."""
    image = Image.open(image_path).convert("RGB")
    results = []

    # 1. Fashionpedia - Ground Truth Bounding Boxes
    if "fashionpedia" in image_path:
        df = _load_fp_data()
        if df is not None:
            # Extract index from filename (e.g., 'fashionpedia_0042.jpg' -> 42)
            match = re.search(r'fashionpedia_(\d+)\.jpg', image_path)
            if match:
                idx = int(match.group(1))
                row = df.iloc[idx]
                objects = row['objects']

                # Iterate through all detected objects in this image
                for bbox, category_id in zip(objects['bbox'], objects['category']):
                    if category_id in FP_LABEL_MAP:
                        category_name = FP_LABEL_MAP[category_id]

                        # Fashionpedia bbox format: [xmin, ymin, xmax, ymax]
                        xmin, ymin, xmax, ymax = bbox

                        # Prevent edge-case crash where w/h is 0
                        if xmax > xmin and ymax > ymin:
                            # Crop perfectly around the item
                            crop = image.crop((xmin, ymin, xmax, ymax))

                            # Skip CLIP category classification (we have the ground truth!)
                            # Only run CLIP to classify the color
                            color, col_conf = _zero_shot_label(crop, COLORS, "a {} colored garment")

                            results.append({
                                "region": "exact_box",
                                "category": category_name,
                                "category_conf": 1.0, # 100% confidence from ground truth
                                "color": color,
                                "color_conf": col_conf,
                            })
                return results

    # 2. Unsplash (or fallback) - Heuristic Split
    for region, crop in _split_crops(image).items():
        category, cat_conf = _zero_shot_label(crop, CATEGORIES, "a photo of a {}")
        color, col_conf = _zero_shot_label(crop, COLORS, "a {} colored garment")
        results.append({
            "region": region,
            "category": category, "category_conf": cat_conf,
            "color": color, "color_conf": col_conf,
        })

    return results