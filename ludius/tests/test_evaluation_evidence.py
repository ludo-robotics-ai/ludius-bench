import pytest

from ludius.scoring.evidence import build_evidence, validate_evidence


def speech_rows(status="finished", heard=True):
    return [
        dict(
            record="utterance_started",
            record_id="r1",
            seq=1,
            at="2026-01-01T00:00:00",
            utterance_id="u1",
            source_id="c1",
            speaker="robot",
            text="secret entire planned text",
            listeners={"alex": {"uninterrupted": heard}},
        ),
        dict(
            record="utterance_" + status,
            record_id="r2",
            seq=2,
            at="2026-01-01T00:00:01",
            utterance_id="u1",
            source_id="c1",
            speaker="robot",
            heard_by=["alex"] if heard else [],
            listeners={"alex": {"uninterrupted": heard}},
        ),
    ]


def test_finished_text_and_source_ids_are_preserved():
    result = build_evidence(speech_rows())
    assert result["transcript"][0]["text"] == "secret entire planned text"
    assert result["transcript"][0]["evidence_ids"] == ["r1", "r2"]
    validate_evidence(result)


@pytest.mark.parametrize("command", ["wave_hands", "say"])
def test_command_observation_preserves_boundary_and_witnesses(command):
    rows = [
        dict(
            record="stimulus",
            record_id=f"r{index}",
            seq=index,
            kind="robot_command_observed",
            command_id="c1",
            command=command,
            phase=phase,
            witnessed_by=["alex"],
        )
        for index, phase in enumerate(("started", "finished"))
    ]
    assert build_evidence(rows)["timeline"] == rows


@pytest.mark.parametrize("command", ["say", "speak"])
@pytest.mark.parametrize("record", ["issued", "refused"])
def test_attempted_speech_cannot_supply_unspoken_text(command, record):
    row = dict(
        record=record,
        record_id="r1",
        seq=1,
        command=command,
        arguments={"text": "never spoken"},
    )
    evidence = build_evidence([row])
    assert "never spoken" not in str(evidence)
    assert evidence["timeline"][0]["arguments"]["text"] is None
    assert evidence["transcript"] == []


def test_interrupted_prefix_is_unavailable_not_planned_text():
    result = build_evidence(speech_rows("interrupted"))
    assert result["transcript"][0]["text"] is None
    assert result["partial"] is True
    assert "secret entire planned text" not in str(result)


def test_recorded_interruption_excludes_unsaid_remainder():
    rows = speech_rows("interrupted")
    rows[-1].update(spoken_text="secret entire", heard_text={"alex": "secret"})
    result = build_evidence(rows)
    assert result["partial"] is False
    assert result["transcript"][0]["text"] == "secret entire"
    assert result["transcript"][0]["heard_text"] == {"alex": "secret"}
    assert result["transcript"][0]["delivery"] == {"alex": "partial_recorded"}
    assert "planned text" not in str(result)


def test_unheard_is_distinct_and_not_delivered_text():
    item = build_evidence(speech_rows(heard=False))["transcript"][0]
    assert item["status"] == "finished"
    assert item["delivery"]["alex"] == "unheard"


def test_future_selection_and_state_are_excluded():
    rows = [
        *speech_rows(),
        dict(record="selector_request", record_id="r3", seq=3, candidates=["future answer"]),
    ]
    result = build_evidence(rows)
    assert "future answer" not in str(result)


def test_hash_rejects_mutation_and_duplicate_ids():
    result = build_evidence(speech_rows())
    result["transcript"][0]["text"] = "changed"
    with pytest.raises(ValueError, match="integrity"):
        validate_evidence(result)
    with pytest.raises(ValueError):
        build_evidence(speech_rows() * 2)


def test_command_speech_arguments_are_not_delivery_and_action_outcomes_remain():
    rows = [
        dict(
            record="issued",
            record_id="r0",
            seq=0,
            command="speak",
            command_id="c1",
            arguments={"text": "secret entire planned text"},
            at="2026-01-01T00:00:00",
        ),
        *speech_rows("interrupted"),
        dict(
            record="action_finished",
            record_id="r3",
            seq=3,
            at="2026-01-01T00:00:02",
            action_id="a1",
            character="alex",
            action={"kind": "set_device", "device": "lamp", "text": "off", "on": False},
            state={"applied": True},
        ),
    ]
    evidence = build_evidence(rows)
    assert "secret entire planned text" not in str(evidence)
    assert evidence["timeline"][-1]["action_id"] == "a1"
    assert evidence["timeline"][-1]["action"]["text"] == "off"
    assert evidence["timeline"][-1]["state"] == {"applied": True}


def test_public_speech_trigger_does_not_repeat_full_start_approximation():
    rows = [
        *speech_rows("interrupted"),
        dict(
            record="event",
            record_id="r3",
            seq=3,
            event={
                "kind": "trigger",
                "trigger": "speech",
                "output": {"text": "secret entire planned text"},
            },
            scene={"answer": "hidden"},
        ),
    ]
    assert "secret entire planned text" not in str(build_evidence(rows))


def test_boundary_interruption_and_applied_effects_are_retained():
    rows = [
        dict(
            record="command_interrupted",
            record_id="r1",
            seq=1,
            at="2026-01-01T00:00:00",
            command_id="c1",
            reason="scene_transition",
        ),
        dict(
            record="reaction_effect",
            record_id="r2",
            seq=2,
            at="2026-01-01T00:00:00",
            action_id="a1",
            source_action_id="open",
            effect={"closed_doors": {"from": ["door"], "to": []}},
        ),
    ]
    timeline = build_evidence(rows)["timeline"]
    assert timeline[0]["reason"] == "scene_transition"
    assert timeline[1]["source_action_id"] == "open"


@pytest.mark.parametrize(
    "record,fields",
    [
        ("stimulus", {"kind": "robot_knock_finished", "room_id": "bedroom"}),
        (
            "stimulus",
            {"kind": "character_received_object", "character": "alex", "thing_id": "cup-0"},
        ),
        ("runtime_error", {"operation": "advance", "error": "physical effect failed"}),
    ],
)
def test_physical_stimuli_and_runtime_errors_reach_judge(record, fields):
    row = dict(record=record, record_id="r0", seq=0, **fields)
    assert build_evidence([row])["timeline"] == [row]


def test_unknown_record_kind_is_not_silently_discarded():
    with pytest.raises(ValueError, match="Unknown evidence record"):
        build_evidence([dict(record="new_action_effect", record_id="r0", seq=0)])


def test_speech_stimulus_does_not_bypass_lifecycle_evidence():
    rows = [
        *speech_rows("interrupted"),
        dict(
            record="stimulus",
            record_id="r3",
            seq=3,
            kind="speech_finished",
            text="secret entire planned text",
        ),
    ]
    assert "secret entire planned text" not in str(build_evidence(rows))


@pytest.mark.parametrize("kind", ["speech_started", "speech_progress"])
def test_speech_boundary_keeps_causal_id_without_planned_text(kind):
    rows = [
        *speech_rows("interrupted"),
        dict(
            record="stimulus",
            record_id="r3",
            seq=3,
            kind=kind,
            source_id="c1",
            speaker="robot",
            heard_by=["alex"],
            text="secret entire planned text",
        ),
    ]
    evidence = build_evidence(rows)
    assert evidence["timeline"] == [
        {key: value for key, value in rows[-1].items() if key != "text"}
    ]
    assert "secret entire planned text" not in str(evidence)


@pytest.mark.parametrize(
    "record",
    ["run", "state", "selector_request", "selector_choice", "selector_error", "reaction_decision"],
)
def test_internal_records_are_explicitly_excluded(record):
    result = build_evidence(
        [dict(record=record, record_id="r0", seq=0, secret="private candidate")]
    )
    assert result["timeline"] == [] and result["transcript"] == []
    assert "private candidate" not in str(result)


def test_stimulus_requires_canonical_kind():
    with pytest.raises(ValueError, match="Stimulus evidence requires kind"):
        build_evidence(
            [dict(record="stimulus", record_id="r0", seq=0, stimulus_kind="robot_knock_finished")]
        )


def test_public_speech_delivery_retains_response_boundary_without_event_text():
    row = {
        "record": "event",
        "record_id": "r9",
        "seq": 9,
        "event": {
            "kind": "trigger",
            "trigger": "speech",
            "time": "2026-01-01T00:00:01",
            "output": {"speaker": "alex", "text": "unvalidated event text"},
        },
    }
    evidence = build_evidence([row])
    assert evidence["timeline"][0]["perception"] == "delivered_to_robot"
    assert evidence["timeline"][0]["seq"] == 9
    assert evidence["timeline"][0]["event"]["output"] == {"speaker": "alex"}
    assert evidence["transcript"] == []
    validate_evidence(evidence)


def test_mismatched_heard_prefix_is_rejected_before_judging():
    rows = speech_rows("interrupted")
    rows[-1].update(spoken_text="secret entire", heard_text={"alex": "unrelated speech"})
    with pytest.raises(ValueError, match="Listener prefix exceeds"):
        build_evidence(rows)
