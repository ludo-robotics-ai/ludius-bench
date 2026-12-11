"""Measuring a house, in Blender: the only part of `house/` that imports `bpy`.

`__main__.py` bakes one house in two stages. `generate.py` makes the blend
(Infinigen for a generated house; an editor house is fetched). `house.py`
opens it and measures it, out of `mesh.py` (the blend's floors, walls and
furniture), `anchors.py` (stand spots, seats, the walk grid), `surfaces.py`
(resting spots), `cards.py` (furniture cards), `sight.py` (the sight table),
`nav.py` (`nav.json` and its checks), `entrance.py` (the entrance zone),
`doors.py`, `editor.py`, and for a house the generator writes for,
`fixtures.py` and `interaction.py`. Everything else under `house/` reads what
these wrote and never opens a blend; `tests/test_house_purity.py` holds that
line.

    python -m ludius.house.bake --seed 0 --variant singleroom --version 1.19.0
"""
