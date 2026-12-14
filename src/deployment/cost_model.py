from __future__ import annotations

def estimate_relative_compute(route_name: str) -> float:
    mapping = {
        "cheap": 1.0,
        "standard": 2.0,
        "expensive": 4.0,
        "static": 2.0,
    }
    return float(mapping.get(route_name, 2.0))
