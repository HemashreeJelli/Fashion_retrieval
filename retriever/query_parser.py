"""Stage 0: parse a natural-language query into structured slots
{garments: [{category, color}], scene, style}.

Rule-based rather than LLM-based: the query vocabulary is predictable,
so a keyword/regex parser is reliable and has zero extra model or dependency cost.
An LLM-based parser can be swapped in if the query vocabulary needs to grow.
"""
import re

from indexer.extract_attributes import CATEGORIES, COLORS

SCENE_KEYWORDS = {
    "office interior": ["office", "workplace", "business"],
    "city street": ["street", "city", "walk"],
    "park": ["park", "bench"],
    "home interior": ["home", "house", "living room"],
}
STYLE_KEYWORDS = {
    "formal": ["formal", "business", "professional"],
    "casual": ["casual", "weekend", "everyday"],
}
COLOR_WINDOW = 20  # chars to look back from a garment mention for its color

# Words that carry no attribute signal on their own -- excluded when building the
# leftover-term list below, so common function words never get matched against captions.
_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "of", "for", "with", "and", "or", "is",
    "are", "person", "someone", "wearing", "bright", "inside", "sitting", "setting",
    "while", "outfit", "attire",
}


def _known_vocabulary() -> set:
    """All words already covered by a structured slot (category/color/scene/style
    keywords), so they don't get double-counted as 'leftover' terms."""
    vocab = set(CATEGORIES) | set(COLORS)
    for kws in SCENE_KEYWORDS.values():
        vocab.update(kws)
    for kws in STYLE_KEYWORDS.values():
        vocab.update(kws)
    return vocab


_KNOWN_VOCAB = _known_vocabulary()


def parse_query(query: str) -> dict:
    q = query.lower()

    garments = []
    for category in CATEGORIES:
        for match in re.finditer(rf"\b{re.escape(category)}s?\b", q):
            preceding = q[max(0, match.start() - COLOR_WINDOW):match.start()]
            # find every color mention in the window, keep the one closest to the garment
            color_hits = [(preceding.rfind(c), c) for c in COLORS if c in preceding]
            color = max(color_hits)[1] if color_hits else None
            garments.append({"category": category, "color": color})

    scene = next((s for s, kws in SCENE_KEYWORDS.items() if any(k in q for k in kws)), None)
    style = next((s for s, kws in STYLE_KEYWORDS.items() if any(k in q for k in kws)), None)

    # Fallback signal for Stage 2: words the structured vocab doesn't cover at all
    # (e.g. "denim", "striped", "running") get checked against each image's free-form
    # BLIP caption instead of being silently dropped.
    words = re.findall(r"[a-z]+", q)
    leftover_terms = [
        w for w in words
        if w not in _STOPWORDS and w not in _KNOWN_VOCAB and len(w) > 2
    ]

    return {
        "garments": garments,
        "scene": scene,
        "style": style,
        "leftover_terms": leftover_terms,
        "raw_query": query,
    }