"""`scene/` is the seam, so it must not learn what draws it.

The rule is in AGENTS.md and this is what enforces it. Written before anything
relies on the boundary, because a direction nothing verifies is a comment.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "ludius"
SCENE = SRC / "scene"

FORBIDDEN_PREFIXES = ("bpy", "mathutils", "ludius.simulator")


def _package_of(path: Path) -> str:
    """The dotted package a file sits in, found by walking up while there is an
    `__init__.py`.

    Not `path.relative_to(SRC.parent)`: that only works for files under `src/`,
    and `debug_ui/` sits beside it — which turned this helper into a ValueError
    for the one test that checks the page's reach.
    """
    parts: list[str] = []
    folder = path.parent
    while (folder / "__init__.py").is_file():
        parts.insert(0, folder.name)
        folder = folder.parent
    return ".".join(parts)


def _imported_modules(path: Path, *, submodules_of: tuple[str, ...] = ()) -> set[str]:
    """Every module this file imports, with relative imports resolved.

    Resolving them is the point: `from ..simulator import engine` inside
    `scene/` reaches straight through the seam, and skipping relative imports
    left the guard with a hole exactly where it was supposed to be solid.

    `submodules_of` names the packages whose `from <pkg> import a` binds a
    submodule: with `("ludius.simulator",)`, `from ludius.simulator import
    render` records `ludius.simulator.render` instead of the package alone,
    which is what a check on the submodule's name needs. It is a parameter and
    not the default because the same syntax over a package that re-exports —
    `from ludius.capabilities import build`, the function beside the module of
    that name — binds an attribute, and the AST cannot tell the two apart; the
    door tests read an exact module name and would call that re-export a reach
    past the door.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    package = _package_of(path)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    names.add(node.module)
                    if node.module in submodules_of:
                        names.update(f"{node.module}.{a.name}" for a in node.names)
                continue
            # `.` is this package, `..` is its parent, and so on.
            parts = package.split(".")
            base = parts[: len(parts) - (node.level - 1)]
            if node.module:
                names.add(".".join([*base, node.module]))
            else:
                # `from .. import simulator` — the names are the submodules.
                names.update(".".join([*base, a.name]) for a in node.names)
    return names


def test_scene_reaches_neither_the_simulator_nor_blender() -> None:
    offenders: list[str] = []
    for path in sorted(SCENE.rglob("*.py")):
        for module in sorted(_imported_modules(path)):
            if module.startswith(FORBIDDEN_PREFIXES):
                offenders.append(f"{path.relative_to(SRC)} imports {module}")
    assert not offenders, "the scene schema must not know what draws it: " + "; ".join(offenders)


def test_the_urdf_arithmetic_reaches_no_blender() -> None:
    """The URDF reader the renderer poses the robot with names no framework.

    It is what puts forward kinematics in the one-second suite instead of in the
    invariants script, and it is what keeps Blender holding no kinematic state.
    """
    path = SRC / "urdf.py"
    offenders = sorted(
        module for module in _imported_modules(path) if module.startswith(("bpy", "mathutils"))
    )
    assert not offenders, f"urdf.py must stay pure: imports {offenders}"


def test_character_actions_reach_no_renderer() -> None:
    """What a character does to the scene is arithmetic on the scene.

    `simulator/render/` names bpy, so importing it here would drag Blender into
    the one-second suite and into every engine step. The direction is stated in
    the module's own docstring; this is what verifies it.
    """
    path = SRC / "simulator" / "character_actions.py"
    offenders = sorted(
        module
        for module in _imported_modules(path, submodules_of=("ludius.simulator",))
        if module.startswith(("bpy", "mathutils", "ludius.simulator.render"))
    )
    assert not offenders, f"character_actions.py must not know what draws it: imports {offenders}"


def test_the_renderer_guard_reads_a_package_level_import(tmp_path) -> None:
    """`from ludius.simulator import render` names the package, and the guard
    above reads submodule names — so it has to expand that form or the one
    import it exists to catch walks past it. This says the expansion is there,
    and that the forms `character_actions.py` really uses stay unexpanded.
    """
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from ludius.simulator import render\n"
        "from ludius.simulator.commands import giving_hand, surface_spots\n"
        "import ludius.simulator.locate\n"
    )
    assert _imported_modules(probe, submodules_of=("ludius.simulator",)) == {
        "ludius.simulator",
        "ludius.simulator.render",
        "ludius.simulator.commands",
        "ludius.simulator.locate",
    }


def test_nothing_in_the_benchmark_imports_its_doors() -> None:
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        for module in sorted(_imported_modules(path)):
            if module.split(".")[0] in ("debug_ui", "serve"):
                offenders.append(f"{path.relative_to(SRC)} imports {module}")
    assert not offenders, "the doors are outside the benchmark: " + "; ".join(offenders)


def test_the_machine_door_reaches_only_capabilities() -> None:
    """`serve/` IS the reach a control system has, handed over HTTP — so it is
    held to exactly that reach: `ludius.capabilities`, nothing further in."""
    door = SRC.parent.parent / "serve"
    offenders: list[str] = []
    for path in sorted(door.rglob("*.py")):
        for module in sorted(_imported_modules(path)):
            if module.startswith("ludius") and module != "ludius.capabilities":
                offenders.append(f"{path.name} imports {module}")
    assert not offenders, "serve reaches past the seam: " + "; ".join(offenders)


def test_the_page_reaches_only_its_two_doors() -> None:
    """The debug page is two seats. In Drive a person stands in for a control
    system, held to the reach a real one has: `ludius.capabilities`. In
    Scenarios a person reads the week's structure off the files — which the
    runtime surface deliberately never shows — through the package that owns
    them: `ludius.scenarios`. Package doors, no submodules; anything else
    the page wants goes through a re-export, where it is a named decision.
    (The page also mounts `serve/`'s router — not a
    `ludius` package, and checked by the serve test above.)"""
    page = SRC.parent.parent / "debug_ui"
    offenders: list[str] = []
    for path in sorted(page.rglob("*.py")):
        for module in sorted(_imported_modules(path)):
            if not module.startswith("ludius"):
                continue
            if module not in ("ludius.capabilities", "ludius.scenarios"):
                offenders.append(f"{path.name} imports {module}")
    assert not offenders, "the page reaches past its two doors: " + "; ".join(offenders)


def test_the_harness_is_not_importable_here() -> None:
    """A change that needs `ludius_agent` belongs in another repository path."""
    from importlib.util import find_spec

    assert find_spec("ludius_agent") is None, (
        "ludius_agent resolves in this environment; this component assembles no harness"
    )


def test_scoring_reads_json_without_simulator_or_capability_imports() -> None:
    offenders = []
    for path in sorted((SRC / "scoring").rglob("*.py")):
        for module in sorted(_imported_modules(path)):
            if module.startswith(("ludius.simulator", "ludius.capabilities", "bpy", "mathutils")):
                offenders.append(f"{path.relative_to(SRC)} imports {module}")
    assert not offenders, "scoring must read committed evidence: " + "; ".join(offenders)
