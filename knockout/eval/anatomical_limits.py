"""Anatomical joint-range sanity ceiling for soma23, in radians.

soma23's MJCF joint range is a uniform +/-180deg on every DOF (no anatomical
backstop from physics -- see docs/superpowers/specs/2026-07-08-deep-dive-soma23.md
Sec 3). Each joint is a generic 3-orthogonal-hinge ball-joint approximation
with no designated per-axis flexion semantics, so this applies one coarse,
axis-agnostic ceiling to every DOF rather than claiming per-joint anatomical
precision. This is a knockout-owned constraint ADDED on top of the MJCF:
physics permits these poses, but an imitation clip should not produce them.
"""
import math

GENERIC_HINGE_CEILING_RAD = math.radians(150.0)
