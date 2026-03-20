"""
Vertical profile registry.

Discovers and loads vertical profiles by name.
"""
from __future__ import annotations

from pipeline.verticals.base import VerticalProfile

# Registry populated by imports below
_REGISTRY: dict[str, type[VerticalProfile]] = {}


def register(cls: type[VerticalProfile]) -> type[VerticalProfile]:
    """Decorator to register a vertical profile class."""
    instance = cls()
    _REGISTRY[instance.name] = cls
    return cls


def get_vertical(name: str) -> VerticalProfile:
    """Load a vertical profile by name."""
    # Lazy import all verticals to populate registry
    _ensure_loaded()

    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(
            f"Unknown vertical '{name}'. Available: {available}"
        )
    return _REGISTRY[name]()


def list_verticals() -> list[dict[str, str]]:
    """List all available verticals with metadata."""
    _ensure_loaded()
    result = []
    for name in sorted(_REGISTRY.keys()):
        profile = _REGISTRY[name]()
        result.append({
            "name": profile.name,
            "display_name": profile.display_name,
            "description": profile.description,
            "classes": list(profile.class_ids.keys()),
            "imagery_sources": profile.imagery_sources,
        })
    return result


_loaded = False


def _ensure_loaded():
    """Import all vertical modules to trigger registration."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    # Import each vertical module — @register decorators populate _REGISTRY
    import pipeline.verticals.golf  # noqa: F401
    import pipeline.verticals.pool_detection  # noqa: F401
    import pipeline.verticals.agriculture  # noqa: F401
