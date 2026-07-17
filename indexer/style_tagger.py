import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

STYLES = ["formal", "casual"]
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

def tag_style(image_path: str):
    model, processor = _load()
    image = Image.open(image_path).convert("RGB")
    prompts = [f"a photo of a person dressed in {s} attire" for s in STYLES]
    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits_per_image[0]
    probs = logits.softmax(dim=0)
    idx = int(probs.argmax())
    return STYLES[idx], float(probs[idx])