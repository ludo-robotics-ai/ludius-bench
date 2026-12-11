"""Sparse contact is acceptable only after settling within the burial limit."""

from types import SimpleNamespace

import pytest
from mathutils import Matrix, Vector

from ludius.simulator.render import RenderError
from ludius.simulator.render.person import seat


@pytest.mark.parametrize(
    "contact,buried,settled,accepted",
    [(2, 0.0, True, True), (1, 0.0, True, False), (2, 0.061, True, False), (2, 0.0, False, False)],
)
def test_seated_contact_boundary(monkeypatch, contact, buried, settled, accepted):
    pelvis = SimpleNamespace(head=Vector((0, 0, 0)))
    rig = SimpleNamespace(
        name="Theo",
        location=Vector((0, 0, 0)),
        matrix_world=Matrix.Identity(4),
        pose=SimpleNamespace(bones={"Bip01 Pelvis": pelvis}),
    )
    monkeypatch.setattr(seat, "stand_at", lambda *args, **kwargs: None)
    monkeypatch.setattr(seat, "_pose_seated", lambda *args: None)
    monkeypatch.setattr(seat, "_glute_verts", lambda *args: [Vector((0, 0, 0))])
    monkeypatch.setattr(seat, "_settle", lambda *args: settled)
    monkeypatch.setattr(seat, "_plant_feet", lambda *args: None)
    monkeypatch.setattr(seat, "_buried_and_contact", lambda *args: (buried, contact))
    args = (rig, None, Vector((0, 0, 0.5)), Vector((1, 0, 0)), None, 0.5, 0.0)
    if accepted:
        seat.sit_at(*args)
    else:
        with pytest.raises(RenderError, match="could not seat Theo"):
            seat.sit_at(*args)
