"""`house/` reads what the bake wrote; only `house/bake/` opens a blend.

The rule is in `house/bake/__init__.py` and AGENTS.md; this is what enforces
it. A reader that imported `bpy` would put Blender in the running process,
and one that imported the simulator would turn the house into a consumer of
what consumes it.
"""

from __future__ import annotations

import ast
from pathlib import Path

from test_scene_purity import _imported_modules

import ludius.house

SRC = Path(__file__).resolve().parents[1] / "src" / "ludius"
FORBIDDEN = ("bpy", "mathutils", "ludius.simulator", "ludius.house.bake")


def _under(module: str, roots: tuple[str, ...]) -> bool:
    """Whether `module` is one of `roots` or inside one: a boundary test, not a
    string prefix, so `ludius.house.bake` does not claim `ludius.house.bakery`."""
    return any(module == root or module.startswith(root + ".") for root in roots)


def test_house_readers_reach_neither_blender_nor_the_simulator_nor_the_bake() -> None:
    offenders = []
    for path in sorted((SRC / "house").glob("*.py")):
        for module in sorted(_imported_modules(path)):
            if _under(module, FORBIDDEN):
                offenders.append(f"{path.name} imports {module}")
    assert not offenders, "a house reader must not open a blend: " + "; ".join(offenders)


def test_things_reach_no_blender() -> None:
    offenders = []
    for path in sorted((SRC / "things").glob("*.py")):
        for module in sorted(_imported_modules(path)):
            if _under(module, ("bpy", "mathutils")):
                offenders.append(f"{path.name} imports {module}")
    assert not offenders, "things/ reads indexes, it does not open blends: " + "; ".join(offenders)


#: Runtime rules over the house, not a reading of it (`house/__init__.py`).
NOT_READ_API = ("ludius.house.occupancy",)


def test_the_running_benchmark_reads_the_house_only_through_its_package() -> None:
    """The simulator, the capabilities, `serve/` and `debug_ui/` name a house
    module nowhere but `occupancy`: what they read of a house is
    `ludius.house.__all__`."""
    component = SRC.parent.parent
    roots = (SRC / "simulator", SRC / "capabilities", component / "serve", component / "debug_ui")
    offenders = []
    for path in sorted(p for root in roots for p in root.rglob("*.py")):
        offenders += [
            f"{path.name} imports {module}"
            for module in sorted(_imported_modules(path))
            if _under(module, ("ludius.house",)) and module not in ("ludius.house", *NOT_READ_API)
        ]
        offenders += [
            f"{path.name} imports {alias.name} from ludius.house"
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module == "ludius.house"
            for alias in node.names
            if alias.name not in ludius.house.__all__
        ]
    assert not offenders, "read a house through `ludius.house`: " + "; ".join(offenders)
