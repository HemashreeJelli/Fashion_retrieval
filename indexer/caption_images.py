"""Free-form BLIP caption per image -- a safety-net signal for anything the fixed
attribute/scene vocabulary does not cover (fabric, action, style cues).
"""
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

_MODEL_NAME = "Salesforce/blip-image-captioning-base"
_model = None
_processor = None


def _load():
    global _model, _processor
    if _model is None:
        _model = BlipForConditionalGeneration.from_pretrained(_MODEL_NAME).eval()
        _processor = BlipProcessor.from_pretrained(_MODEL_NAME)
        if torch.cuda.is_available():
            _model = _model.to("cuda")
    return _model, _processor


def caption(image_path: str) -> str:
    model, processor = _load()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=30)
    return processor.decode(out[0], skip_special_tokens=True)
