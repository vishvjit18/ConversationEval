"""Optional verbalized confidence labels for UI or logging."""


def confidence_band(confidence: float) -> str:
    """Map a 0.0–1.0 confidence to a coarse label."""
    c = float(confidence)
    if c >= 0.7:
        return "high"
    if c >= 0.35:
        return "medium"
    return "low"
