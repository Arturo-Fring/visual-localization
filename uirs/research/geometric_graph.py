"""Observation-level graphs derived from reconstructed 3D landmark tracks.

Two image nodes are co-visible iff the SfM model assigned observations in
both images to the same 3D point. This does not imply a robot can travel
between camera positions or that their images look globally similar.
"""

from __future__ import annotations

from collections.abc import Mapping, Iterable


def covisibility_edges(
    tracks_by_image: Mapping[str, Iterable[int]], min_shared: int = 2,
) -> list[dict[str, int | str]]:
    """Count |P_i ∩ P_j| after deduplicating each image's point IDs."""
    if type(min_shared) is not int or min_shared <= 0:
        raise ValueError("min_shared must be a positive integer")
    tracks = {name: set(points) for name, points in tracks_by_image.items()}
    names = sorted(tracks)
    return [
        {"source": first, "target": second, "shared_points": count}
        for i, first in enumerate(names)
        for second in names[i + 1:]
        if (count := len(tracks[first] & tracks[second])) >= min_shared
    ]
