"""body_geometry reads the soma23 MJCF directly -- confirmed values below are
taken from a live read of third_party/ProtoMotions/protomotions/data/assets/mjcf/soma23_humanoid.xml,
not hand-guessed, so a future MJCF edit that changes these will fail this test loudly."""
from knockout.eval.body_geometry import body_bounding_radii, self_collision_exclusion_pairs
from knockout.eval.harness import mjcf_path_from_robot_config, soma23_robot_config


def _mjcf_path() -> str:
    return mjcf_path_from_robot_config(soma23_robot_config())


def test_body_bounding_radii_covers_every_body_with_a_geom():
    radii = body_bounding_radii(_mjcf_path())

    assert radii["Hips"] == 0.08  # sphere, size=[0.08]
    assert radii["Neck1"] == 0.04  # capsule, size=[0.04]
    assert radii["Head"] == 0.105  # box, size=[0.075, 0.075, 0.105] -> max half-extent
    assert len(radii) == 23


def test_self_collision_exclusion_pairs_matches_mjcf_contact_block():
    pairs = self_collision_exclusion_pairs(_mjcf_path())

    assert frozenset(("Hips", "Spine2")) in pairs
    assert frozenset(("RightArm", "Chest")) in pairs
    assert frozenset(("LeftArm", "Spine2")) in pairs
    assert len(pairs) == 12
