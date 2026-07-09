"""Self-collision geometry extracted directly from the soma23 MJCF -- body
bounding radii and the rig author's own <contact><exclude> pairs. Single
source of truth per CLAUDE.md: never hand-restate MJCF geometry."""
from __future__ import annotations

from dm_control import mjcf


def body_bounding_radii(mjcf_path: str) -> dict[str, float]:
    """One conservative bounding-sphere radius per body, from its <geom> size:
    sphere/capsule -> size[0] (the radius); box -> the largest half-extent (a
    coarser but conservative proxy for a box's true bounding sphere, matching
    this suite's existing coarse/axis-agnostic precedent, e.g.
    anatomical_limits.py's GENERIC_HINGE_CEILING_RAD)."""
    root = mjcf.from_path(mjcf_path)
    radii: dict[str, float] = {}
    for body in root.find_all("body"):
        if not body.geom:
            continue
        geom = body.geom[0]
        if geom.type == "box":
            radii[body.name] = float(max(geom.size))
        else:
            radii[body.name] = float(geom.size[0])
    return radii


def self_collision_exclusion_pairs(mjcf_path: str) -> set[frozenset[str]]:
    """The MJCF's own <contact><exclude> list -- adjacent-body pairs the rig
    author already decided should never register self-collision (e.g.
    overlapping torso segments at the rest pose)."""
    root = mjcf.from_path(mjcf_path)
    pairs: set[frozenset[str]] = set()
    if root.contact is not None:
        for exclude in root.contact.exclude:
            pairs.add(frozenset((exclude.body1.name, exclude.body2.name)))
    return pairs
