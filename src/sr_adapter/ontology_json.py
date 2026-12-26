"""Parse unambiguous JSON at the ontology host / model boundary."""
import json
import math


def loads(raw):
    def unique_keys(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("JSON keys must occur once")
        return values

    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("Expected a finite JSON number")
        return value

    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=finite, parse_float=finite)
