"""The render cache: content-keyed, house-scoped, and generation-fenced.

The view digest keys what the picture is OF; the generation keys what DRAWS
it — the render package's own source and the data it poses with. A renderer
edit that changes no field name still changes the pixels, and the matcher
already taught this component what trusting a hand-bumped version number
costs: the generation is hashed off the contents, never declared.
"""

from __future__ import annotations

from ludius.simulator.render.cache import RenderCache, renderer_generation
from ludius.simulator.render.config import RenderConfig


def make_inputs(tmp_path):
    src = tmp_path / "render"
    src.mkdir()
    (src / "equirect.py").write_text("def draw(): ...")
    (src / "faces.py").write_text("EYE_MAX_DEG = 25.0")
    data = tmp_path / "grips.json"
    data.write_text('{"rows": 76}')
    assets = tmp_path / "assets"
    (assets / "rocketbox").mkdir(parents=True)
    (assets / "rocketbox" / "Female_Adult_01.fbx").write_bytes(b"x" * 64)
    return [src], [data], [assets]


def test_the_same_inputs_hash_the_same(tmp_path) -> None:
    sources, data, assets = make_inputs(tmp_path)
    assert renderer_generation(sources, data, assets) == renderer_generation(sources, data, assets)


def test_editing_render_source_moves_the_generation(tmp_path) -> None:
    sources, data, assets = make_inputs(tmp_path)
    before = renderer_generation(sources, data, assets)
    (sources[0] / "faces.py").write_text("EYE_MAX_DEG = 20.0")
    assert renderer_generation(sources, data, assets) != before


def test_a_nested_render_module_is_inside_the_fence(tmp_path) -> None:
    # The whole point is that a renderer edit moves the generation; a module
    # in a subpackage is still the renderer.
    sources, data, assets = make_inputs(tmp_path)
    (sources[0] / "poses").mkdir()
    (sources[0] / "poses" / "arms.py").write_text("REACH = 1")
    before = renderer_generation(sources, data, assets)
    (sources[0] / "poses" / "arms.py").write_text("REACH = 2")
    assert renderer_generation(sources, data, assets) != before


def test_moving_a_module_between_subpackages_moves_the_generation(tmp_path) -> None:
    # Identity is the relative path, not the basename: the same bytes under a
    # different module path are a different renderer. The rename here keeps
    # the sorted walk order, so only the path in the hash can catch it.
    sources, data, assets = make_inputs(tmp_path)
    (sources[0] / "poses").mkdir()
    (sources[0] / "poses" / "arms.py").write_text("REACH = 1")
    before = renderer_generation(sources, data, assets)
    (sources[0] / "poses").rename(sources[0] / "zoses")
    assert renderer_generation(sources, data, assets) != before


def test_editing_posing_data_moves_the_generation(tmp_path) -> None:
    sources, data, assets = make_inputs(tmp_path)
    before = renderer_generation(sources, data, assets)
    data[0].write_text('{"rows": 77}')
    assert renderer_generation(sources, data, assets) != before


def test_an_asset_arriving_or_growing_moves_the_generation(tmp_path) -> None:
    sources, data, assets = make_inputs(tmp_path)
    before = renderer_generation(sources, data, assets)
    (assets[0] / "rocketbox" / "Male_Adult_01.fbx").write_bytes(b"y" * 32)
    added = renderer_generation(sources, data, assets)
    assert added != before
    (assets[0] / "rocketbox" / "Male_Adult_01.fbx").write_bytes(b"y" * 33)
    assert renderer_generation(sources, data, assets) != added


def test_assets_are_fenced_by_name_and_size_not_content(tmp_path) -> None:
    # The declared boundary: an asset tree is manifested as (path, size), so a
    # same-size content swap is invisible. Assets arrive as published versions
    # whose files realistically never swap at equal size; hashing gigabytes on every
    # server start is the cost this line refuses to pay.
    sources, data, assets = make_inputs(tmp_path)
    before = renderer_generation(sources, data, assets)
    (assets[0] / "rocketbox" / "Female_Adult_01.fbx").write_bytes(b"z" * 64)
    assert renderer_generation(sources, data, assets) == before


def test_a_missing_source_dir_is_an_absence_not_an_empty_one(tmp_path) -> None:
    # The contract holds for sources too: gone and empty are different states,
    # or a wiped checkout would silently share a generation with a bare one.
    _sources, data, assets = make_inputs(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    gone = tmp_path / "gone"
    assert renderer_generation([empty], data, assets) != renderer_generation([gone], data, assets)


def test_a_missing_input_is_a_deterministic_absence_not_a_crash(tmp_path) -> None:
    # A machine without the asset fetch still runs renderless; its generation
    # says "absent" and moves the moment the assets arrive.
    sources, data, assets = make_inputs(tmp_path)
    with_assets = renderer_generation(sources, data, assets)
    without = renderer_generation(sources, data, [tmp_path / "nowhere"])
    assert without != with_assets
    assert without == renderer_generation(sources, data, [tmp_path / "nowhere"])


def test_the_cache_lives_under_its_generation_and_reaps_the_old_ones(tmp_path) -> None:
    config = RenderConfig()
    root = tmp_path / "render_cache"
    for stale in ("aaaa", "bbbb"):
        (root / stale).mkdir(parents=True)
        (root / stale / "old.png").write_bytes(b"png")
    cache = RenderCache(root, config, generation="cccc")
    assert cache.dir == root / "cccc"
    cache.reap(keep=2)
    kept = sorted(p.name for p in root.iterdir())
    # The newest two survive: the live generation and the most recent stale one.
    assert "cccc" in kept and len(kept) == 2


def test_the_live_generation_survives_reap_even_when_its_directory_is_old(tmp_path) -> None:
    # mkdir(exist_ok=True) does not refresh an existing directory's mtime, so
    # on a restart the live generation can be the oldest directory on disk —
    # after a detour through another branch, for instance. It is exempt from
    # the sort, not ranked in it.
    import os

    config = RenderConfig()
    root = tmp_path / "render_cache"
    (root / "live").mkdir(parents=True)
    (root / "live" / "warm.png").write_bytes(b"png")
    os.utime(root / "live", (1_000_000_000, 1_000_000_000))  # ancient
    for stale in ("aaaa", "bbbb"):
        (root / stale).mkdir(parents=True)
    cache = RenderCache(root, config, generation="live")
    cache.reap(keep=2)
    kept = sorted(p.name for p in root.iterdir())
    assert "live" in kept and (root / "live" / "warm.png").is_file()
    assert len(kept) == 2
