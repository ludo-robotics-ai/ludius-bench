"""The dependency rule, held by a test rather than by review.

``ludius/`` is another package, and so is ``ludius-gen/``; the repository
allows no import across either line. The seam is the benchmark's served four-call surface
— observation, event, issue, advance, view — reached over HTTP at runtime.
"""

import ast
import importlib.util
import tomllib
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]


FORBIDDEN = ("ludius", "ludius_gen")


def test_ludius_never_resolves():
    # A resolvable `ludius` means a path dependency or a PYTHONPATH reached
    # across two projects; deleting one must not break the other.
    for name in FORBIDDEN:
        assert importlib.util.find_spec(name) is None, name


def test_no_module_imports_the_benchmark_or_the_generator():
    paths = sorted(
        path for root in ("src", "tests", "examples") for path in (COMPONENT / root).rglob("*.py")
    )
    assert COMPONENT / "tests" / "test_boundaries.py" in paths
    offenders = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            offenders += [
                f"{path.relative_to(COMPONENT)} imports {name}"
                for name in names
                if name.split(".")[0] in FORBIDDEN
            ]
    assert not offenders


def test_the_manifest_declares_no_path_dependency():
    manifest = tomllib.loads((COMPONENT / "pyproject.toml").read_text())
    sources = manifest.get("tool", {}).get("uv", {}).get("sources", {})
    entries = [
        (name, entry)
        for name, value in sources.items()
        for entry in (value if isinstance(value, list) else [value])
    ]
    assert not [name for name, entry in entries if "path" in entry]


def test_this_package_resolves():
    # The seam test above runs in an environment where an illegitimate import
    # COULD have resolved — otherwise it proves nothing.
    assert importlib.util.find_spec("ludius_agent") is not None


def test_the_interim_copies_are_gone():
    # The kernel is src/ludius_agent/harness; a straggler under interim/ would mean
    # two harnesses answering one import name's grep.
    assert not (COMPONENT / "interim").exists()
    assert not (COMPONENT / "src/ludius_agent/inbox-source.json").exists()


def test_only_binding_imports_the_session_kernel():
    kernel = COMPONENT / "src/ludius_agent/harness"
    offenders = []
    for path in (COMPONENT / "src").rglob("*.py"):
        if path.is_relative_to(kernel):
            continue
        tree = ast.parse(path.read_text())
        imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imported += [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        if (
            any(name and name.startswith("ludius_agent.harness") for name in imported)
            and path != COMPONENT / "src/ludius_agent/binding.py"
        ):
            offenders.append(str(path.relative_to(COMPONENT)))
    assert not offenders


def test_binding_resolves_the_harness_without_retired_names():
    import ludius_agent.harness
    from ludius_agent import binding

    assert binding.Inbox.__module__ == "ludius_agent.harness.inbox"
    assert Path(ludius_agent.harness.__file__).resolve().parent == (
        COMPONENT / "src/ludius_agent/harness"
    )
    for retired in (
        "_ludius_inbox",
        "inbox_watch_harness",
        "esh",
        "ludo_harness",
        "ludo_session",
        "ludo_agent",
    ):
        assert importlib.util.find_spec(retired) is None
