"""Bonus S3: Strict verifier for JSON output with `net_quantity`."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Verify a JSON completion containing only integer field `net_quantity`.

    Rejects non-JSON, extra/missing keys, duplicate keys, bool/float/str values,
    non-canonical integer answers, and truncated completions.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    try:
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return 0.0
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return 0.0
    value = parsed["net_quantity"]
    if type(value) is not int:
        return 0.0
    return 1.0 if value == int(answer) else 0.0
