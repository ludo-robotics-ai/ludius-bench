"""The benchmark imports neither the generator nor the control system.

`ludius-gen` imports this package and `ludius-agent` talks to it over HTTP;
both arrows point here, so nothing here may point back, in code or in the
manifest.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from test_scene_purity import _imported_modules

COMPONENT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("ludius_gen", "ludius_agent")


def test_no_module_imports_the_generator_or_the_control_system() -> None:
    roots = [COMPONENT / name for name in ("src", "serve", "debug_ui", "tools", "tests")]
    paths = sorted(path for root in roots for path in root.rglob("*.py"))
    assert COMPONENT / "tests" / "test_dependency_rules.py" in paths
    offenders = [
        f"{path.relative_to(COMPONENT)} imports {module}"
        for path in paths
        for module in sorted(_imported_modules(path))
        if module.split(".")[0] in FORBIDDEN
    ]
    assert not offenders, "the benchmark reaches out: " + "; ".join(offenders)


def test_the_manifest_declares_no_path_dependency() -> None:
    manifest = tomllib.loads((COMPONENT / "pyproject.toml").read_text())
    sources = manifest.get("tool", {}).get("uv", {}).get("sources", {})
    entries = [
        (name, entry)
        for name, value in sources.items()
        for entry in (value if isinstance(value, list) else [value])
    ]
    assert not [name for name, entry in entries if "path" in entry]
