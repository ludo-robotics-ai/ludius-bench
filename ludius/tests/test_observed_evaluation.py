import pytest
from pydantic import ValidationError

from ludius.episodes.evaluation import EventMatch
from ludius.scoring.checks import matches_record


def test_observed_command_phase_and_witness_are_distinct_filters():
    row = {
        "record": "stimulus",
        "kind": "robot_command_observed",
        "command": "moveto",
        "phase": "started",
        "witnessed_by": ["amy", "bob"],
    }
    match = EventMatch(
        record="stimulus", kind="robot_command_observed", phase="started", witnessed_by="amy"
    )
    assert matches_record(match, row)
    assert not matches_record(match, {**row, "phase": "finished"})
    assert not matches_record(match, {**row, "witnessed_by": ["bob"]})
    assert not matches_record(match, {**row, "witnessed_by": []})
    assert row["witnessed_by"] == ["amy", "bob"]


@pytest.mark.parametrize("field", [{"phase": "started"}, {"witnessed_by": "amy"}])
def test_observation_filters_reject_other_event_kinds(field):
    with pytest.raises(ValidationError, match="require robot_command_observed"):
        EventMatch(record="stimulus", kind="speech_finished", **field)
