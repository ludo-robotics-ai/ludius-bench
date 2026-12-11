"""What the generator may import, held as a test.

It imports the benchmark, through the one path dependency on `../ludius`, and
never the control system. Inside it, each stage imports only the stages before
it and the shared modules, at module top, with no cycle.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]


def _package_of(path: Path) -> str:
    """The dotted package a file sits in, found by walking up while there is an
    `__init__.py`."""
    parts: list[str] = []
    folder = path.parent
    while (folder / "__init__.py").is_file():
        parts.insert(0, folder.name)
        folder = folder.parent
    return ".".join(parts)


def _imported_modules(path: Path) -> set[str]:
    """Every module this file imports, with relative imports resolved."""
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
                continue
            parts = package.split(".")
            base = parts[: len(parts) - (node.level - 1)]
            if node.module:
                names.add(".".join([*base, node.module]))
            else:
                names.update(".".join([*base, a.name]) for a in node.names)
    return names


def test_the_generator_runs_nothing() -> None:
    """The generator composes text against schemas and never runs a world: no
    engine, no renderer, no door, no Blender. Of `ludius.capabilities` it may
    import only `ludius.capabilities.build`, the one module that knows where
    the catalogues are on disk, to read the benchmark's words."""
    generator = COMPONENT / "src" / "ludius_gen"
    forbidden = ("ludius.simulator", "bpy", "mathutils", "serve", "debug_ui")
    offenders: list[str] = []
    for path in sorted(generator.rglob("*.py")):
        for module in sorted(_imported_modules(path)):
            reaches_capabilities = (
                module.startswith("ludius.capabilities") and module != "ludius.capabilities.build"
            )
            if module.startswith(forbidden) or reaches_capabilities:
                offenders.append(f"{path.relative_to(generator)} imports {module}")
    assert not offenders, "the generator runs nothing: " + "; ".join(offenders)


def test_the_generator_imports_at_module_top() -> None:
    """A generator module imports what it needs at its top, so the import graph
    the tests here read is the whole graph: an import inside a function hides a
    dependency, and the cycle it was put there to dodge."""
    generator = COMPONENT / "src" / "ludius_gen"
    offenders = [
        f"{path.relative_to(generator)}:{node.lineno}"
        for path in sorted(generator.rglob("*.py"))
        for function in ast.walk(ast.parse(path.read_text(), filename=str(path)))
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(function)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert not offenders, "imports inside a function: " + "; ".join(offenders)


# The stages in the order the pipeline runs them, and the modules every stage
# shares. A stage imports the shared modules and the stages before it; a shared
# module imports no stage. The README's Stages table says what each decides.
STAGES = ("key", "week", "answers", "runtime", "emit")
SHARED = (
    "_errors",
    "assets",
    "check",
    "initial_reactions",
    "knowledge",
    "llm",
    "materials",
    "prompt_resources",
    "schema",
)
ENTRY = ("__main__", "_pipeline", "cli")


def _generator_modules() -> dict[str, Path]:
    source = COMPONENT / "src"
    return {
        ".".join(path.relative_to(source).with_suffix("").parts).removesuffix(".__init__"): path
        for path in sorted((source / "ludius_gen").rglob("*.py"))
    }


def _generator_imports(path: Path, modules: dict[str, Path]) -> set[str]:
    """The generator modules a file imports, the package itself aside. `from
    pkg import name` counts `pkg.name` when that is a module, so a submodule
    imported by name is an edge like any other."""

    def resolve(module: str) -> str:
        while module and module not in modules:
            module = module.rpartition(".")[0]
        return module

    found = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            found.update(resolve(alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module, f"{path}: a relative import"
            found.update(
                f"{node.module}.{alias.name}"
                if f"{node.module}.{alias.name}" in modules
                else resolve(node.module)
                for alias in node.names
            )
    return found - {"", "ludius_gen"}


def test_each_stage_imports_only_the_stages_before_it() -> None:
    modules = _generator_modules()
    tops = {name.split(".")[1] for name in modules if name != "ludius_gen"}
    assert tops == {*STAGES, *SHARED, *ENTRY}, "every top-level name is a stage, shared or an entry"
    offenders = []
    for name, path in modules.items():
        top = name.split(".")[1] if name != "ludius_gen" else ENTRY[0]
        if top in ENTRY:
            continue
        allowed = set(SHARED) if top in SHARED else {*SHARED, *STAGES[: STAGES.index(top)]}
        for module in sorted(_generator_imports(path, modules)):
            if module.split(".")[1] not in {top, *allowed}:
                offenders.append(f"{name} imports {module}")
    assert not offenders, "a stage reaches one after it: " + "; ".join(offenders)


def test_no_generator_module_imports_itself_back() -> None:
    modules = _generator_modules()
    edges = {name: _generator_imports(path, modules) - {name} for name, path in modules.items()}
    cycles = []

    def visit(name: str, stack: list[str]) -> None:
        for target in sorted(edges[name]):
            if target in stack:
                cycles.append(" -> ".join([*stack[stack.index(target) :], target]))
            elif target not in done:
                visit(target, [*stack, target])
        done.add(name)

    done: set[str] = set()
    for name in modules:
        if name not in done:
            visit(name, [name])
    assert not cycles, "import cycles: " + "; ".join(sorted(set(cycles)))


def test_nothing_imports_the_control_system() -> None:
    paths = sorted(path for root in ("src", "tests") for path in (COMPONENT / root).rglob("*.py"))
    assert COMPONENT / "tests" / "test_dependency_rules.py" in paths
    offenders = [
        f"{path.relative_to(COMPONENT)} imports {module}"
        for path in paths
        for module in sorted(_imported_modules(path))
        if module.split(".")[0] == "ludius_agent"
    ]
    assert not offenders, "the generator reaches the control system: " + "; ".join(offenders)


def test_the_only_path_dependency_is_the_benchmark() -> None:
    manifest = tomllib.loads((COMPONENT / "pyproject.toml").read_text())
    sources = manifest.get("tool", {}).get("uv", {}).get("sources", {})
    entries = [
        (name, entry)
        for name, value in sources.items()
        for entry in (value if isinstance(value, list) else [value])
    ]
    assert [(name, entry["path"]) for name, entry in entries if "path" in entry] == [
        ("ludius", "../ludius")
    ]
