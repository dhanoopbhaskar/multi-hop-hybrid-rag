"""Parse JSON objects from LLM responses that may be fenced or chatty."""

from __future__ import annotations

import json
from typing import Any, Optional


def parse_json_response(text: str, default: Optional[Any] = None) -> Any:
    """Return the JSON payload in ``text``.

    LLMs frequently wrap JSON in Markdown fences (```` ```json ... ``` ````)
    or add a sentence before/after the object.  This helper tolerates both and
    raises ``ValueError`` when no JSON object can be recovered.
    """
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned[:4].lower() == "json":
            cleaned = cleaned[4:].strip()

    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    if default is not None:
        return default
    raise ValueError("No JSON object found in LLM response")
