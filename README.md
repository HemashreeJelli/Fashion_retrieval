# Multimodal Fashion & Context Retrieval

An intelligent image search engine that retrieves fashion images from a dataset based on natural-language descriptions. It is specifically designed to understand not just "what" someone is wearing (attributes like category and color), but also "where" they are (context/scene) and their "vibe" (style), solving the **compositionality** limitation of vanilla CLIP models (e.g., distinguishing between a *"red tie and white shirt"* vs. a *"white tie and red shirt"*).

### Dataset
The search database consists of:
* **600 images** from the Fashionpedia dataset (representing clothing categories and color variations).
* **87 images** from the Unsplash API (providing scene and environment diversity).
* **Custom images** for edge-case validation.

The full dataset of images is stored on Google Drive and can be downloaded [here](https://drive.google.com/drive/folders/1VH7xYAOYYp9Qi0Zk9BGPr-HrnkQ1Bm4y?usp=sharing).

---

## The 4-Stage Retrieval Cascade

Rather than relying on a single global text-to-image embedding search, the system uses a **4-stage cascade pipeline** to retrieve and re-rank candidates:

```
    [ Natural Language Query ]
               │
               ▼
   Stage 0: Query Parsing        ──► NL Query -> Structured Slots
   (retriever/query_parser.py)       {garments: [{category, color}], scene, style}
               │
               ▼
   Stage 1: Dense Recall         ──► FashionCLIP text-image embedding + FAISS
   (retriever/dense_recall.py)       -> Recalls top ~150 candidates (cheap, recall-oriented)
               │
               ▼
   Stage 2: Attribute Rerank     ──► Soft slot matching of garments, scenes, styles,
   (retriever/attribute_rerank.py)   and BLIP captions -> top ~30 candidates
               │
               ▼
   Stage 3: VLM Grounding        ──► BLIP-VQA verification check
   (retriever/vlm_verify.py)         ("Does this image show <query>?") -> final top-k
```

### Why a Cascade?
* **Zero-Shot Embeddings (Stages 1 & 2)** scale cheaply across large collections but struggle with fine-grained binding (compositionality).
* **Structured Parsing (Stage 2)** solves compositionality by matching attributes per-garment, but is brittle on its own for out-of-vocabulary terms. A **BLIP caption fallback** captures leftover query terms.
* **VLM Verification (Stage 3)** is semantically robust but computationally expensive; running it only on the top ~30 shortlist keeps the pipeline scalable.

---

## Indexing Pipeline (Part A)
For every image in the dataset, the indexer computes the following metadata once and stores it to disk:
* **Per-Garment Attributes** ([indexer/extract_attributes.py](indexer/extract_attributes.py)): Garment category and color via zero-shot CLIP classification over cropped regions (exact bounding boxes when available, upper/lower crop splits otherwise).
* **Scene & Style Tags** ([indexer/scene_tagger.py](indexer/scene_tagger.py), [indexer/style_tagger.py](indexer/style_tagger.py)): Zero-shot classification against scene (office, street, park, home) and style (formal, casual) vocabularies.
* **Free-Form Captions** ([indexer/caption_images.py](indexer/caption_images.py)): Generated via BLIP for fallback keyword matching.
* **Dense Embeddings** ([indexer/build_embeddings.py](indexer/build_embeddings.py)): FashionCLIP visual features stored in a FAISS flat index.

---

## Project Structure
* [indexer/](indexer/): Feature extraction and indexing tools (Part A).
* [retriever/](retriever/): Multi-stage query parser, search, and reranking (Part B).
* [eval/](eval/): Baseline comparison and evaluation scripts.
* [fashion_retrieval_colab.ipynb](fashion_retrieval_colab.ipynb): Complete end-to-end runnable notebook.

---

## Quick Start

### 1. Setup Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: .\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Build the Index
Index a folder of images and save the FAISS vector database + records:
```python
from indexer.run_indexer import build_index
build_index(image_dir="data/images", out_dir="data/index")
```

### 3. Query the Pipeline
```python
from retriever.search import load_index, search
index, records_by_id = load_index("data/index")
results = search("A red tie and a white shirt in a formal setting.", index, records_by_id, top_k=5)
```

### 4. Run Evaluation Queries
Compare the cascade pipeline against the vanilla CLIP baseline:
```bash
python -m eval.run_eval_queries
```
