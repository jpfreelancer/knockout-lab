"""Self-collision geometry extracted directly from the soma23 MJCF -- body
bounding radii and the rig author's own <contact><exclude> pairs. Single
source of truth per CLAUDE.md: never hand-restate MJCF geometry."""
from __future__ import annotations

from dm_control import mjcf


def body_bounding_radii(mjcf_path: str) -> dict[str, float]:
    """One conservative bounding-sphere radius per body, from its <geom> size:
    sphere/capsule -> size[0] (the radius); box -> the GEOMETRIC MEAN of the
    3 half-extents. The geometric mean, not the largest half-extent, is used
    for boxes because an isotropic sphere sized by an elongated box's
    longest axis (e.g. soma23's foot: 0.075m length half-extent vs 0.045m
    width half-extent) overstates the box's true cross-section in its
    narrower directions -- confirmed to cause a false self-penetration
    between two feet placed side-by-side at a normal stance width, even
    though the real (non-spherical) boxes never touch
    (training-pipeline-design.md Sec 5.1 bucket 1)."""
    root = mjcf.from_path(mjcf_path)
    radii: dict[str, float] = {}
    for body in root.find_all("body"):
        if not body.geom:
            continue
        geom = body.geom[0]
        if geom.type == "box":
            half_extents = [float(s) for s in geom.size]
            radii[body.name] = (half_extents[0] * half_extents[1] * half_extents[2]) ** (1 / 3)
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
