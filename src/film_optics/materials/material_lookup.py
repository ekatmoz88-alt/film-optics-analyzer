from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar

T = TypeVar("T")

_ALIASES = {
    "Te": "Те",
    "Те": "Te",
}


def resolve_material_key(
    name: str,
    materials: Mapping[str, T],
) -> str | None:
    """Resolve a material name, including the Te/Те spelling alias."""
    if name in materials:
        return name

    alias = _ALIASES.get(name)
    if alias is not None and alias in materials:
        return alias

    return None
