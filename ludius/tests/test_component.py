"""Where content lives on disk: the scratch root's order of precedence."""

from ludius import component


def test_an_explicit_scratch_wins_over_the_variable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path / "from-env"))
    assert component.scratch_root(tmp_path / "given") == tmp_path / "given"


def test_the_variable_wins_over_the_default(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path / "from-env"))
    assert component.scratch_root() == tmp_path / "from-env"


def test_with_neither_the_default_is_used(monkeypatch) -> None:
    monkeypatch.delenv("LUDIUS_SCRATCH", raising=False)
    assert component.scratch_root() == component.DEFAULT_SCRATCH
