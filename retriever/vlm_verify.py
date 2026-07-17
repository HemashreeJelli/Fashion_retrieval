"""Stage 3: VLM grounding re-rank on the small Stage-2 shortlist.

Only ever touches the fixed-size shortlist (~20-50 images), never the full
corpus -- this is what keeps Stage 3 scalable to larger datasets.

Uses BLIP-VQA-base by default. Swap _MODEL_NAME for a BLIP-2 variant
(e.g. "Salesforce/blip2-opt-2.7b", with BlipForQuestionAnswering -> Blip2ForConditionalGeneration)
for stronger grounding if VRAM/time budget allows.
"""
import torch
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor

_MODEL_NAME = "Salesforce/blip-vqa-base"
_model = None
_processor = None


def _load():
    global _model, _processor
    if _model is None:
        _model = BlipForQuestionAnswering.from_pretrained(_MODEL_NAME).eval()
        _processor = BlipProcessor.from_pretrained(_MODEL_NAME)
        if torch.cuda.is_available():
            _model = _model.to("cuda")
    return _model, _processor


def _grounded_yes_score(image_path: str, question: str) -> float:
    model, processor = _load()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, question, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=5)
    answer = processor.decode(out[0], skip_special_tokens=True).lower()
    return 1.0 if "yes" in answer else 0.0


def verify(shortlist, records_by_id, raw_query, top_k=10):
    """shortlist: [(image_id, prior_score), ...] from Stage 2."""
    question = f"Does this image show {raw_query.rstrip('.')}?"
    scored = []
    for image_id, prior_score in shortlist:
        record = records_by_id[image_id]
        vlm_score = _grounded_yes_score(record["path"], question)
        combined = 0.5 * prior_score + 0.5 * vlm_score
        scored.append((image_id, combined))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
