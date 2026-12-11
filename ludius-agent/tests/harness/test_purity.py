"""The import line of `ludius_agent.harness`, held as a test.

The kernel (`harness/*.py`) and its adapters (`harness/adapters/`) import only
the standard library and the harness itself. The providers
(`harness/providers/`) add `requests` and `openai` and nothing else. A world, a
simulator, a benchmark, a robot stack or a new dependency fails here by name,
so the list of what is forbidden never has to be kept.
"""

import ast
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "ludius_agent" / "harness"


def _imports(path: Path) -> set[str]:
    """Top-level names imported absolutely, and `..` for a relative import that
    leaves the harness."""
    depth = len(path.parent.relative_to(PACKAGE).parts) + 1
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level > depth:
            names.add("..")
    return names - sys.stdlib_module_names


def test_kernel_and_adapters_import_only_the_standard_library_and_the_harness():
    paths = [*PACKAGE.glob("*.py"), *(PACKAGE / "adapters").glob("*.py")]
    assert PACKAGE / "adapters" / "model.py" in paths
    offenders = [(str(p.relative_to(PACKAGE)), name) for p in paths for name in _imports(p)]
    assert not offenders


def test_providers_import_only_requests_and_openai():
    modules = {str(p.relative_to(PACKAGE)): _imports(p) for p in PACKAGE.rglob("providers/*.py")}
    assert {"providers/openai_responses.py", "providers/openai_compat.py"} <= set(modules)
    assert set().union(*modules.values()) == {"openai", "requests"}
