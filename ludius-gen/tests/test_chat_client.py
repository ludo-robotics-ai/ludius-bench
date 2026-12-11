"""A chat call made with records is kept once and answered from its record after."""

from ludius_gen.llm.chat import LLMClient


def test_recorded_call_replays_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    live = LLMClient("gpt-4o", "openai", records=tmp_path)
    monkeypatch.setattr(live, "_call", lambda *_: {"answer": 1})
    assert live.json_call("system", "user") == {"answer": 1}
    offline = LLMClient("gpt-4o", "openai", records=tmp_path, offline=True)
    assert offline.json_call("system", "user") == {"answer": 1}
    digest = live._digest("system", "user", 2000)
    assert [path.name for path in tmp_path.iterdir()] == [f"{digest}.json"]
