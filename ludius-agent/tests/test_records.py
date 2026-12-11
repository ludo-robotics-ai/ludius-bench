from ludius_agent.runner.records import ludius_source_sha256


def test_the_ludius_source_hash_follows_every_served_file_and_nothing_else(tmp_path):
    (tmp_path / "src/ludius").mkdir(parents=True)
    (tmp_path / "serve").mkdir()
    module = tmp_path / "src/ludius/engine.py"
    module.write_text("SPEED = 1\n")
    (tmp_path / "serve/__main__.py").write_text("")
    first = ludius_source_sha256(tmp_path)
    (tmp_path / "src/ludius/__pycache__").mkdir()
    (tmp_path / "src/ludius/__pycache__/engine.pyc").write_bytes(b"compiled")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_engine.py").write_text("")
    assert ludius_source_sha256(tmp_path) == first
    (tmp_path / "src/ludius/protocol.json").write_text("{}")
    assert ludius_source_sha256(tmp_path) != first
