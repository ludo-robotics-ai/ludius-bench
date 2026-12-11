"""Entry points release owned authors and keep repair budgets at their boundary."""

from types import SimpleNamespace

import pytest

from ludius_gen import _pipeline


class TrackedAuthor:
    def __init__(self, **kwargs):
        self.active = True
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.active = False
        self.closed = True


@pytest.mark.parametrize("fails", [False, True])
def test_full_generator_closes_author_after_validation(monkeypatch, tmp_path, fails):
    author = TrackedAuthor()
    monkeypatch.setattr(_pipeline, "StructuredAuthor", lambda **_: author)
    world = SimpleNamespace(house=SimpleNamespace(model_dump=lambda **_: {}))
    house = SimpleNamespace(places=SimpleNamespace(names=lambda: {"entrance"}))
    monkeypatch.setattr(_pipeline, "house_view", lambda *_: SimpleNamespace(rooms=()))
    monkeypatch.setattr(_pipeline, "asdict", lambda _: {})
    monkeypatch.setattr(_pipeline, "LLMClient", lambda **_: object())
    monkeypatch.setattr(_pipeline, "stage_key", lambda *_: world)
    monkeypatch.setattr(_pipeline, "HouseStore", lambda: SimpleNamespace(load=lambda _: house))
    monkeypatch.setattr(_pipeline, "snapshot", lambda _: {})
    monkeypatch.setattr(_pipeline, "asset_inventory", lambda: {})
    monkeypatch.setattr(_pipeline, "introduction", lambda _: object())
    monkeypatch.setattr(_pipeline, "stage_week", lambda *_: [])
    monkeypatch.setattr(_pipeline, "introduction", lambda _: object())
    monkeypatch.setattr(_pipeline, "stage_answers", lambda _: None)
    report = object()

    def validate(*args, **kwargs):
        assert kwargs["author"] is author and author.active
        if fails:
            raise ValueError("runtime authoring rejected")
        return report

    monkeypatch.setattr(_pipeline, "stage_validate", validate)
    if fails:
        with pytest.raises(ValueError, match="runtime authoring rejected"):
            _pipeline.generate(0, "sample", out_root=tmp_path)
    else:
        assert _pipeline.generate(0, "sample", out_root=tmp_path) == (
            tmp_path / "sample",
            report,
        )
    assert author.closed


def test_full_generator_closes_author_when_key_preparation_fails(monkeypatch, tmp_path):
    author = TrackedAuthor()
    monkeypatch.setattr(_pipeline, "StructuredAuthor", lambda **_: author)

    def fail(*_):
        assert author.active
        raise ValueError("key preparation rejected")

    monkeypatch.setattr(_pipeline, "stage_key", fail)
    with pytest.raises(ValueError, match="key preparation rejected"):
        _pipeline.generate(0, "sample", out_root=tmp_path)
    assert author.closed
