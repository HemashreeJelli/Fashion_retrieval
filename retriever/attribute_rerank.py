"""Stage 2: re-rank Stage-1 candidates using parsed garment/scene/style slot
matches, plus a caption fallback for anything outside that fixed vocabulary.

This is the actual fix for compositionality:
garment attributes are matched per-instance against the parsed query slots, not
by global embedding similarity. Used as a soft re-ranking signal, not a hard
filter -- a crude attribute extractor will misclassify some cases, and a hard
filter would silently drop correct images instead of just scoring them lower.

Caption fallback: query terms that don't match any known category/color/scene/
style keyword (e.g. "denim", "striped", "running") are checked against each
image's free-form BLIP caption instead of being dropped silently.
"""


def _garment_match_score(parsed_garments, record_garments, min_conf=0.5):
    if not parsed_garments:
        return 0.0
    hits = 0
    for pg in parsed_garments:
        for rg in record_garments:
            if rg["category_conf"] < min_conf:
                continue  # too uncertain to count as a match either way
            category_match = pg["category"] == rg["category"]
            color_match = pg["color"] is None or pg["color"] == rg["color"]
            if category_match and color_match:
                hits += 1
                break
    return hits / len(parsed_garments)


def _caption_match_score(leftover_terms, caption):
    """Fraction of out-of-vocabulary query terms that appear in the image's
    caption. Returns 0.0 if there are no leftover terms, so this stays inert
    for queries the fixed vocabulary already fully covers."""
    if not leftover_terms or not caption:
        return 0.0
    caption_lower = caption.lower()
    hits = sum(1 for term in leftover_terms if term in caption_lower)
    return hits / len(leftover_terms)


def rerank(candidates, records_by_id, parsed_query, top_k=30, attribute_weight=0.5):
    scored = []
    for image_id, dense_score in candidates:
        record = records_by_id[image_id]
        garment_score = _garment_match_score(parsed_query["garments"], record["garments"])
        scene_score = 1.0 if parsed_query["scene"] and parsed_query["scene"] == record["scene"] else 0.0
        style_score = 1.0 if parsed_query["style"] and parsed_query["style"] == record.get("style") else 0.0
        caption_score = _caption_match_score(parsed_query.get("leftover_terms"), record.get("caption"))

        attribute_score = (
            0.40 * garment_score
            + 0.20 * scene_score
            + 0.20 * style_score
            + 0.20 * caption_score
        )
        combined = (1 - attribute_weight) * dense_score + attribute_weight * attribute_score
        scored.append((image_id, combined))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]