"""Execution logs expose committed physical effects to pure scorers."""

import json

from test_handover import HELD
from test_stop import Creep, _sim
from test_walk import sim as corridor_sim
from test_walk import world

from ludius.scoring.evidence import build_evidence
from ludius.simulator.commands import COMMANDS


def rows(sim):
    return [json.loads(line) for line in sim.log.path.read_text().splitlines()]


def test_records_have_stable_monotonic_identity_and_committed_batches(tmp_path):
    sim = _sim(tmp_path)
    batches = []
    sim.log.state_observer = lambda state, records: batches.append((state, records))

    sim.issue("say", {"text": "hello again"})

    written = rows(sim)
    assert [row["seq"] for row in written] == list(range(len(written)))
    assert [row["record_id"] for row in written] == [f"r{i}" for i in range(len(written))]
    state, records = batches[-1]
    assert state == records[-1]
    assert state["record"] == "state"
    assert [row["record"] for row in records] == [
        "issued",
        "command_started",
        "utterance_started",
        "state",
    ]
    assert state["scene"]["running"][0]["name"] == "say"

    state["scene"]["running"].clear()
    records[0]["command"] = "changed"
    assert rows(sim)[-1]["scene"]["running"][0]["name"] == "say"
    assert rows(sim)[-4]["command"] == "say"


def test_intermediate_command_effect_is_factual_evidence(tmp_path, monkeypatch):
    monkeypatch.setitem(COMMANDS, "creep", Creep)
    sim = _sim(tmp_path)
    command_id = sim.issue("creep", {})
    sim.issue(
        "say",
        {"text": "one two three four five six seven eight nine ten eleven twelve thirteen"},
    )

    sim.advance()

    effects = [row for row in rows(sim) if row["record"] == "effect_applied"]
    assert effects
    assert effects == [
        {
            "record": "effect_applied",
            "at": str(sim.scene.at),
            "command_id": command_id,
            "command": "creep",
            "effect": {
                "robot": {
                    "from": {
                        "place": "living-room",
                        "at": "floor-0",
                        "facing": "floor-1",
                        "holding": {},
                    },
                    "to": {
                        "place": "living-room",
                        "at": "floor-0",
                        "facing": "floor-9",
                        "holding": {},
                    },
                }
            },
            "seq": effects[0]["seq"],
            "record_id": effects[0]["record_id"],
        }
    ]
    evidence = build_evidence(rows(sim))
    assert any(row["record_id"] == effects[0]["record_id"] for row in evidence["timeline"])


def test_transfer_remains_evidence_after_the_handover_is_stopped(tmp_path):
    sim = corridor_sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=HELD,
        holding={"right": "cup-0"},
    )
    command_id = sim.issue("handover", {"target": "emily"})
    sim.issue("say", {"text": "one two three four five six"})
    sim.advance()
    sim.issue("stop", {"command_id": command_id})
    sim.advance()
    sim.advance()

    evidence = build_evidence(rows(sim))
    effect = next(
        row
        for row in evidence["timeline"]
        if row["record"] == "effect_applied" and row["command_id"] == command_id
    )
    assert effect["effect"]["people"]["emily"]["to"]["holding"] == {"right": "cup-0"}
    assert any(
        row["record"] == "command_interrupted" and row["command_id"] == command_id
        for row in evidence["timeline"]
    )
    assert sim.scene.people["emily"].holding == {"right": "cup-0"}
