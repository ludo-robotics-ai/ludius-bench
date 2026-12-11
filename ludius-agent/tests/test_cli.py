"""CLI resolves independent model settings before expensive boot."""

import pytest

from ludius_agent.runner import cli


def run_args(tmp_path):
    return [
        "--scenario",
        "emily-alone",
        "--run",
        str(tmp_path / "run"),
        "--actor-model",
        "acting-choice",
        "--actor-base-url",
        "http://127.0.0.1:8000/v1",
    ]


def test_roles_take_the_actors_endpoint_unless_given_their_own(monkeypatch, tmp_path):
    monkeypatch.setenv("ACTOR_KEY", "actor-test-secret")
    monkeypatch.setenv("MEMORY_KEY", "memory-test-secret")
    calls = []
    monkeypatch.setattr(cli, "evaluate", lambda config, **kwargs: calls.append((config, kwargs)))
    assert (
        cli.main(
            [
                *run_args(tmp_path),
                "--no-face-boxes",
                "--actor-key-env",
                "ACTOR_KEY",
                "--memory-model",
                "remembering-choice",
                "--memory-key-env",
                "MEMORY_KEY",
            ]
        )
        == 0
    )
    config, kwargs = calls[0]
    assert config.actor.name == "acting-choice"
    assert config.actor.base_url == "http://127.0.0.1:8000/v1"
    assert config.aux.name == "acting-choice"
    assert config.aux.base_url == config.actor.base_url
    assert config.aux.api_key == "actor-test-secret"
    assert kwargs == {}
    assert config.aux.tool_choice == "none"
    assert not config.aux.parallel_tool_calls
    assert not config.face_boxes
    assert config.episodes == ()
    assert config.memory.name == "remembering-choice"
    assert config.memory.reasoning_effort == "medium"
    assert config.memory.api_key == "memory-test-secret"
    assert config.memory.tool_choice == "none" and not config.memory.parallel_tool_calls


def test_a_local_server_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []
    monkeypatch.setattr(cli, "evaluate", lambda config, **kwargs: calls.append(config))
    assert cli.main(run_args(tmp_path)) == 0
    assert calls[0].actor.api_key == calls[0].memory.api_key == ""


def test_a_role_on_its_own_endpoint_never_gets_the_actors_key(monkeypatch, tmp_path):
    monkeypatch.setenv("ACTOR_KEY", "actor-test-secret")
    calls = []
    monkeypatch.setattr(cli, "evaluate", lambda config, **kwargs: calls.append(config))
    extra = ["--actor-key-env", "ACTOR_KEY", "--aux-base-url", "http://127.0.0.1:9000/v1"]
    assert cli.main([*run_args(tmp_path), *extra]) == 0
    assert calls[0].aux.api_key == ""
    assert calls[0].memory.api_key == "actor-test-secret"


def test_a_named_key_variable_must_hold_a_key(monkeypatch, tmp_path):
    monkeypatch.setenv("EMPTY_KEY", " ")
    calls = []
    monkeypatch.setattr(cli, "evaluate", lambda *a, **kw: calls.append(a))
    assert cli.main([*run_args(tmp_path), "--actor-key-env", "EMPTY_KEY"]) == 2
    assert not calls


@pytest.mark.parametrize("missing", ["--actor-model", "--actor-base-url"])
def test_the_actor_has_no_default(monkeypatch, tmp_path, missing):
    run = run_args(tmp_path)
    i = run.index(missing)
    with pytest.raises(SystemExit):
        cli.parser().parse_args(run[:i] + run[i + 2 :])


@pytest.mark.parametrize(
    "extra",
    [
        ["--episodes", "introduction,introduction"],
        ["--same-instant-limit", "0"],
        ["--actor-base-url", "https://user:secret@example.com"],
        ["--actor-base-url", "https://api.openai.com:bad/v1"],
        ["--actor-context", "8"],
        ["--actor-key-env", "MISSING_KEY"],
    ],
)
def test_invalid_cli_never_boots(monkeypatch, tmp_path, capsys, extra):
    monkeypatch.setenv("OPENAI_API_KEY", "test-provider-secret")
    calls = []
    monkeypatch.setattr(cli, "evaluate", lambda *a, **kw: calls.append(a))
    assert cli.main([*run_args(tmp_path), *extra]) == 2
    assert not calls
    assert "test-provider-secret" not in capsys.readouterr().err


def test_episodes_and_no_memory_reach_the_config(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-provider-secret")
    calls = []
    monkeypatch.setattr(cli, "evaluate", lambda config, **kwargs: calls.append(config))
    run = run_args(tmp_path)
    assert cli.main([*run, "--episodes", "a,b", "--no-memory"]) == 0
    assert calls[0].episodes == ("a", "b") and calls[0].memory is None
    assert calls[0].human_model == "z-ai/glm-5.3-flash"
    assert calls[0].memory_cache is None
    assert cli.main([*run, "--memory-cache", str(tmp_path / "first" / "memory")]) == 0
    assert calls[1].memory_cache == tmp_path / "first" / "memory"
    assert cli.main([*run, "--human-model", "openrouter/z-ai/glm-5.3-flash"]) == 0
    assert calls[2].human_model == "openrouter/z-ai/glm-5.3-flash"


def test_the_ablation_switches_reach_the_config(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-provider-secret")
    calls = []
    monkeypatch.setattr(cli, "evaluate", lambda config, **kwargs: calls.append(config))
    run = run_args(tmp_path)
    assert cli.main([*run, "--history-in-prompt", "--tools", "served", "--plain-context"]) == 0
    assert cli.main(run) == 0
    off, on = calls
    assert (off.history_in_prompt, off.toolset_provenance, off.plain_context) == (
        True,
        {"builtin": "served"},
        True,
    )
    assert off.memory is None
    assert (on.history_in_prompt, on.toolset_provenance, on.plain_context) == (
        False,
        {"builtin": "default"},
        False,
    )
    assert on.memory is not None
