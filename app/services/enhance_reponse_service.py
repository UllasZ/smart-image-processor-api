import json
from typing import List

import google.generativeai as genai

from app.config import settings
from app.models.image import SummariseItem, PairwiseSimilarity


def _llm(model_name: str = settings.GEMINI_LLM_MODEL):
    return genai.GenerativeModel(model_name)

def _safe_text(resp) -> str:
    try:
        return (resp.text or "").strip()
    except Exception:
        return ""

def enhance_summary_with_gemini(items: List[SummariseItem], baseline: str) -> str:
    """
    Ask Gemini to produce a concise, user-friendly summary in Markdown,
    using the captions/tags/EXIF we already computed. Falls back to baseline.
    """
    if not settings.GEMINI_ENHANCE:
        return baseline

    try:
        model = _llm()
        content = {
            "instruction": (
                "Rewrite a short, helpful summary of these image(s). "
                "Be concise (3–6 bullets or a tight paragraph). "
                "Highlight subjects, settings, colors, and notable EXIF (camera, date). "
                "Avoid hallucinations; stick to provided data."
            ),
            "baseline": baseline,
            "items": [
                {
                    "id": it.id,
                    "caption": it.caption,
                    "tags": it.tags,
                    "exif": it.technical.get("exif", {}),
                }
                for it in items
            ],
        }
        resp = model.generate_content(
            [
                "You are a careful, factual writing assistant.",
                "Return markdown only (no preambles).",
                {"mime_type": "application/json", "data": json.dumps(content)},
            ],
            generation_config={"temperature": 0.6}
        )
        text = _safe_text(resp)
        return text or baseline
    except Exception:
        return baseline

def enhance_compare_with_gemini(
    items: List[SummariseItem],
    baseline_overview: str,
    pairwise: List[PairwiseSimilarity],
    common_tags: List[str],
    diff_lines: List[str],
) -> str:
    """
    Ask Gemini to write a crisp comparison overview. Returns Markdown text.
    Falls back to the baseline overview.
    """
    if not settings.GEMINI_ENHANCE:
        return baseline_overview

    try:
        model = _llm()
        content = {
            "instruction": (
                "Write a crisp comparison overview (2–4 sentences) of the images. "
                "Mention how similar they are overall, what’s common, and what differs. "
                "Be specific, factual, and concise. No extra sections."
            ),
            "baseline_overview": baseline_overview,
            "common_tags": common_tags,
            "differences": diff_lines,
            "items": [
                {
                    "id": it.id,
                    "caption": it.caption,
                    "tags": it.tags,
                    "exif": it.technical.get("exif", {}),
                }
                for it in items
            ],
            "pairwise": [
                {"a": p.a, "b": p.b, "cosine": p.cosine} for p in pairwise
            ],
        }
        resp = model.generate_content(
            [
                "You are a careful, factual writing assistant.",
                "Return a single short paragraph.",
                {"mime_type": "application/json", "data": json.dumps(content)},
            ],
            generation_config={"temperature": 0.5}
        )
        text = _safe_text(resp)
        return text or baseline_overview
    except Exception:
        return baseline_overview
