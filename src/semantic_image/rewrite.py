"""Query understanding: one LLM call turns a query in any language into an English caption plus filters.

Example: "नीले रंग का सोफा" -> caption "blue sofa", filters {"product_type": "SOFA", "color": "Blue"}.
"""
import json
import os

from semantic_image import llm

MODEL = os.getenv("REWRITE_MODEL", "gemini-3.5-flash-lite")  # pinned, not "-latest": results must be reproducible

PROMPT = """You turn shopping queries into input for an English-only CLIP image search.
The query may be conversational, in any language, or code-mixed (e.g. Hinglish, Tenglish).

Return JSON: {{"caption": str, "filters": {{field: value}}}}
- caption: a short English image caption (3-12 words). Drop chat words ("show me", "please"),
  keep objects, colors, materials, translate to English, add nothing new.
- filters: only fields the query states explicitly, each value copied exactly from its list.
  Omit a field when unsure. A color word belongs in the caption too.

Allowed filter values:
{vocab}

Query: {query}"""


def rewrite_strict(query, vocab, model=MODEL):
    """Returns (caption, filters); raises on LLM/JSON failure. Filter values outside `vocab` are dropped."""
    response = llm.chat(
        "gemini",
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": PROMPT.format(vocab=json.dumps(vocab), query=query)}],
        timeout=15,
    )
    out = json.loads(response.choices[0].message.content)
    caption = str(out.get("caption") or query).strip()
    filters = out.get("filters") if isinstance(out.get("filters"), dict) else {}
    return caption, {key: value for key, value in filters.items() if value in vocab.get(key, ())}


def rewrite(query, vocab):
    """App path: falls back to (query, {}) without a key or on any LLM failure, so search never breaks."""
    if not llm.clients("gemini"):
        return query, {}
    try:
        return rewrite_strict(query, vocab)
    except Exception:
        return query, {}
