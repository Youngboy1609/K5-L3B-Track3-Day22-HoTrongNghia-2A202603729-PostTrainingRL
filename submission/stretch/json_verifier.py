"""Strict parser for the optional JSON response format."""

import json


def verify_json(text, answer):
    if not isinstance(text, str) or not isinstance(answer, str):
        return False

    def object_without_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    try:
        value = json.loads(text, object_pairs_hook=object_without_duplicates)
    except (json.JSONDecodeError, ValueError):
        return False
    return (isinstance(value, dict) and type(value.get("net_quantity")) is int
            and str(value["net_quantity"]) == answer)
