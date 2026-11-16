"""A small baseline method: report which known places have each material kind."""
from __future__ import annotations

from collections import Counter

from ..place_materials import PlaceMaterialCatalog


def material_coverage(catalog: PlaceMaterialCatalog) -> dict[str, dict]:
    """Count materials and covered places by kind, without claiming VPR accuracy."""
    counts = Counter(item.kind for item in catalog.materials)
    kinds = sorted(counts)
    return {
        kind: {
            "materials": counts[kind],
            "covered_places": sorted(
                place for place in catalog.known_places
                if catalog.for_place(place, kind=kind)
            ),
            "missing_places": sorted(
                place for place in catalog.known_places
                if not catalog.for_place(place, kind=kind)
            ),
        }
        for kind in kinds
    }
