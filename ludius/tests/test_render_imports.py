"""Every render module imports on its own, in a fresh interpreter.

The suite imports `bpy` long before most render modules, which hides an
import that only works once `bpy` has loaded (`bmesh`, `mathutils`); serve
imports the renderer first thing, so such a module breaks it at boot.
"""

import subprocess
import sys
from pathlib import Path

import pytest

RENDER = Path(__file__).resolve().parents[1] / "src" / "ludius" / "simulator" / "render"
MODULES = sorted(
    "ludius.simulator.render." + ".".join(path.relative_to(RENDER).with_suffix("").parts)
    for path in RENDER.rglob("*.py")
    if path.name != "__init__.py"
)


@pytest.mark.parametrize("module", MODULES)
def test_a_render_module_imports_in_a_fresh_interpreter(module: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]
