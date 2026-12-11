"""Character actions through the simulator: dispatch coverage, engine records, replanning."""

from __future__ import annotations

from datetime import timedelta

import pytest
from character_fixtures import (
    END,
    START,
    cup_in_hand,
    emily,
    fire,
    rows,
    scene_with,
    speech_reaction,
    two_room_sim,
    two_room_world,
)
from start_fixtures import runtime_models

from ludius.episodes.reactions import (
    CHARACTER_ACTIONS,
    ArriveAction,
    GestureAction,
    LeaveAction,
    LookAction,
    MoveAction,
    PickUpAction,
    PutDownAction,
    StandAction,
)
from ludius.house.doors import Door, Doors
from ludius.house.objects import FurnitureCard
from ludius.scene import Scene, ThingInScene
from ludius.simulator.character_actions import apply
from ludius.simulator.commands.walk import walk_end
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog


def cup_resting(at: str) -> Scene:
    return scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={"emily": emily(at=at)},
        robot_at="floor-3",
    )


# One action per member of `CHARACTER_ACTIONS`, with a scene that lets it run.
DISPATCH = {
    MoveAction: (MoveAction(kind="move", to="entrance"), scene_with()),
    LeaveAction: (LeaveAction(kind="leave"), scene_with()),
    ArriveAction: (
        ArriveAction(kind="arrive"),
        scene_with(people={"emily": emily(place=None, at=None, occupation="out")}),
    ),
    StandAction: (
        StandAction(kind="stand"),
        scene_with(people={"emily": emily(posture="sitting", at="seat-0")}),
    ),
    GestureAction: (GestureAction(kind="gesture", gesture="shrug"), scene_with()),
    LookAction: (LookAction(kind="look", at="robot"), scene_with()),
    PutDownAction: (PutDownAction(kind="put_down", on="the desk"), cup_in_hand("floor-2")),
    PickUpAction: (PickUpAction(kind="pick_up", object="the cup"), cup_resting("floor-2")),
}


def test_every_character_action_has_a_dispatch_case():
    """`CHARACTER_ACTIONS` is what the engine matches on and `apply`'s branches
    are what handles it: a ninth member with no branch would reach `apply`'s
    `TypeError` only at run time, in an episode. It fails here instead."""
    assert set(DISPATCH) == set(CHARACTER_ACTIONS)


@pytest.mark.parametrize("cls", CHARACTER_ACTIONS, ids=lambda cls: cls.__name__)
def test_apply_dispatches_and_changes_the_scene(cls, tmp_path):
    action, scene = DISPATCH[cls]
    changed, effect = apply(action, "emily", scene, two_room_world(tmp_path))
    assert changed is not scene
    assert effect["people"]["emily"]


def reaction(*actions: dict, on=None) -> dict:
    return {
        "emily": {
            "reactions": [
                {
                    "id": "act",
                    "on": on or {"kind": "episode_started"},
                    "response": {"mode": "fixed", "actions": list(actions)},
                }
            ]
        }
    }


def test_engine_lands_a_move_as_its_walk_starts_and_finishes_it_when_the_walk_ends(tmp_path):
    # Theo week block-08-pair-2-probe: "Go ahead. I'll move over." then 7 s on the doorway
    # spot. The move lands at once and frees it; the action finishes after the 2 m walk.
    sim = two_room_sim(
        tmp_path, scene_with(), reaction({"kind": "move", "id": "go", "to": "entrance"})
    )
    assert sim.advance(until=START + timedelta(seconds=1)) is None
    assert sim.scene.people["emily"].place == "entrance"
    assert "hall/floor-1" not in sim.world.topology(sim.scene).occupied
    assert not [r for r in rows(tmp_path) if r["record"] == "action_finished"]
    assert sim.advance(until=START + timedelta(seconds=2)) is None
    effects = [r for r in rows(tmp_path) if r["record"] == "reaction_effect"]
    assert len(effects) == 1
    assert effects[0]["source_action_id"] == "go"
    # Runtime rows serialise a datetime with `default=str`, not isoformat.
    assert effects[0]["at"] == str(START)
    assert effects[0]["effect"]["people"]["emily"]["place"] == {"from": "hall", "to": "entrance"}
    finished = [r for r in rows(tmp_path) if r["record"] == "action_finished"]
    assert [r["source_action_id"] for r in finished] == ["go"]
    assert finished[0]["at"] == str(START + timedelta(seconds=2))


def test_engine_resolves_a_move_once_for_its_walk_and_its_landing(tmp_path, monkeypatch):
    # A second resolution of a `near` move could pick another anchor,
    # so the walk would be timed to a spot other than the one the person lands on.
    calls = []

    def counted(*args):
        calls.append(args[0])
        return apply(*args)

    monkeypatch.setattr("ludius.simulator.character_actions.apply", counted)
    sim = two_room_sim(
        tmp_path, scene_with(), reaction({"kind": "move", "id": "go", "to": "entrance"})
    )
    assert sim.advance(until=START + timedelta(seconds=2)) is None
    assert [a.kind for a in calls] == ["move"]


def walker_who_answers(answer: str, *, answer_moves: bool = False) -> dict:
    """Emily walks hall floor-1 to entrance floor-0 (2 m, 2 s) and then says a line;
    another of her reactions answers the robot."""
    return {
        "emily": {
            "reactions": [
                {
                    "id": "walk",
                    "on": {"kind": "episode_started"},
                    "response": {
                        "mode": "fixed",
                        "actions": [
                            {"kind": "move", "to": "entrance"},
                            {"kind": "say", "id": "arrived", "text": "Here I am"},
                        ],
                    },
                },
                {
                    "id": "answer",
                    "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
                    "response": {
                        "mode": "fixed",
                        "actions": [
                            *([{"kind": "look", "at": "robot"}] if answer_moves else []),
                            {"kind": "say", "id": "answer", "text": answer},
                        ],
                    },
                },
            ]
        }
    }


def said_at(tmp_path, source_action_id: str) -> str | None:
    return next(
        (
            r["at"]
            for r in rows(tmp_path)
            if r["record"] == "action_started" and r["source_action_id"] == source_action_id
        ),
        None,
    )


def test_a_walking_person_answers_the_robot_while_walking(tmp_path):
    # Theo week added-v63-si10-probe-08: Aria's answer waited for her walk to the kitchen
    # and was said out of the robot's earshot. The robot's 0.8 s line ends mid-walk, she
    # answers then, heard from where she set off; her own next line still waits for arrival.
    sim = two_room_sim(tmp_path, scene_with(), walker_who_answers("Yes"))
    sim.issue("say", {"text": "Ready?"})
    assert sim.advance().command == "say"
    assert {k: v[:2] for k, v in sim.walking.items()} == {"emily": ("hall", "floor-1")}
    heard = sim.advance()
    assert heard.output == {"text": "Yes", "speaker": "emily"}
    assert heard.time == START + timedelta(seconds=1.6)
    assert said_at(tmp_path, "answer") == str(START + timedelta(seconds=0.8))
    assert sim.advance(until=START + timedelta(seconds=3)) is None
    assert said_at(tmp_path, "arrived") == str(START + timedelta(seconds=2))


def test_a_walk_that_ends_during_an_answer_goes_on_after_it(tmp_path):
    long = "Yes I will be right there with it"  # 8 words, 3.2 s: past the 2 s walk.
    sim = two_room_sim(tmp_path, scene_with(), walker_who_answers(long))
    sim.issue("say", {"text": "Ready?"})
    while sim.advance(until=START + timedelta(seconds=4.5)) is not None:
        pass
    assert sim.reactions.landed == {} and sim.walking == {}
    assert said_at(tmp_path, "arrived") == str(START + timedelta(seconds=4))


def test_a_walking_person_defers_a_reaction_that_does_more_than_speak(tmp_path):
    sim = two_room_sim(tmp_path, scene_with(), walker_who_answers("Yes", answer_moves=True))
    sim.issue("say", {"text": "Ready?"})
    while sim.advance(until=START + timedelta(seconds=1.5)) is not None:
        pass
    assert said_at(tmp_path, "answer") is None
    while sim.advance(until=START + timedelta(seconds=5)) is not None:
        pass
    assert said_at(tmp_path, "arrived") == str(START + timedelta(seconds=2))
    assert said_at(tmp_path, "answer") > str(START + timedelta(seconds=2))


def test_a_move_off_a_seat_is_heard_from_the_seat(tmp_path):
    # Margaret/Arthur week v1.1, ep-5-2: Margaret, on the living-room sofa, got up to tell
    # Arthur in the bedroom. The walk was measured between floor spots only, so a move that
    # set off from a seat would stop the episode.
    sim = two_room_sim(
        tmp_path,
        scene_with(people={"emily": emily(posture="sitting", at="seat-0")}),
        reaction({"kind": "move", "to": "entrance"}),
    )
    assert sim.advance(until=START + timedelta(milliseconds=1)) is None
    moved = sim.scene.people["emily"]
    assert (moved.place, moved.at, moved.posture) == ("entrance", "floor-0", "standing")
    assert sim.walking["emily"][:2] == ("hall", "seat-0")
    assert sim.hearing_scene().people["emily"].at == "seat-0"
    # seat-0 (0.125, 0.625) to entrance floor-0 (2.625, 0.125): 2.55 m.
    assert sim.advance(until=START + timedelta(seconds=2.6)) is None
    assert sim.walking == {}
    assert sim.hearing_scene().people["emily"].at == "floor-0"


def test_a_walk_ending_within_the_first_word_is_heard_from_where_it_lands(tmp_path):
    # Multi-party week tue-0940-scene-01: Hannah's walk ended 0.26 s after the robot began
    # "Found it", and she heard none of it. Who hears a line is who is in earshot as its
    # first word is said, so a walk that ends within that word has already landed.
    sim = two_room_sim(
        tmp_path,
        scene_with(people={"emily": emily(posture="sitting", at="seat-0")}),
        reaction({"kind": "move", "to": "entrance"}),
    )
    assert sim.advance(until=START + timedelta(seconds=2.2)) is None
    # The 2.55 m walk ends at 2.55 s: 0.35 s ahead lands it, 0.3 s does not.
    assert sim.hearing_scene(ahead=timedelta(seconds=0.35)).people["emily"].at == "floor-0"
    assert sim.hearing_scene(ahead=timedelta(seconds=0.3)).people["emily"].at == "seat-0"
    assert sim.hearing_scene().people["emily"].at == "seat-0"


@pytest.mark.parametrize(("seconds_left", "hears"), [(0.2, True), (0.5, False)])
def test_first_word_hearing_through_speech_start_and_checkpoints(tmp_path, seconds_left, hears):
    scene = scene_with(people={"emily": emily(posture="sitting", at="seat-0")})
    scene = scene.model_copy(
        update={"robot": scene.robot.model_copy(update={"place": "entrance", "at": "floor-1"})}
    )
    sim = two_room_sim(tmp_path, scene, reaction({"kind": "move", "to": "entrance"}))
    arrival = sim.walking["emily"][2]
    assert sim.advance(until=arrival - timedelta(seconds=seconds_left)) is None
    sim.issue("say", {"text": "Found it here"})
    assert sim.speech.active["robot"].listeners["emily"].eligible_at_start is hears
    # Check hearing before the walk lands, while the first word is still being said.
    assert sim.advance(until=sim.scene.at + timedelta(seconds=0.1)) is None
    assert sim.speech.active["robot"].listeners["emily"].uninterrupted is hears
    assert sim.advance().command == "say"
    finished = next(
        row
        for row in rows(tmp_path)
        if row["record"] == "utterance_finished" and row["speaker"] == "robot"
    )
    assert ("emily" in finished["heard_by"]) is hears
    assert finished["heard_text"]["emily"] == ("Found it here" if hears else "")


def test_first_observation_includes_silent_start_actions(tmp_path):
    sim = two_room_sim(
        tmp_path, cup_in_hand("floor-2"), reaction({"kind": "put_down", "on": "the desk"})
    )
    assert sim.event() is None
    assert sim.scene.people["emily"].holding == {}
    assert sim.observed_scene == sim.scene


def test_the_robot_sees_the_scene_as_the_event_happened(tmp_path):
    # Multi-party week tue-0240-scene-01: Priya said her line, then put the bottle down at the
    # same instant; the robot was shown the bottle already down and never saw her holding it.
    sim = two_room_sim(
        tmp_path,
        cup_in_hand("floor-2"),
        reaction(
            {"kind": "say", "id": "line", "text": "Off I go."},
            {"kind": "put_down", "id": "rest", "on": "the desk"},
        ),
    )
    heard = sim.advance()
    assert heard.output == {"text": "Off I go.", "speaker": "emily"}
    # The harness collects what else happens at that instant before it shows the robot.
    assert sim.advance(until=heard.time) is None
    assert sim.scene.people["emily"].holding == {}
    assert sim.observed_scene.people["emily"].holding == {"right": "cup-0"}
    assert sim.advance(until=START + timedelta(seconds=5)) is None
    assert sim.observed_scene.people["emily"].holding == {}


def test_a_move_near_a_door_from_a_room_it_does_not_join_ends_beside_it(tmp_path):
    # Margaret/Arthur week v1.1, ep-15-2: Arthur, in the living room, headed for the front
    # door in the entrance. Only his own room's spots were taken for the door's side, none
    # of them reaches it, and the move stopped the episode.
    front = "PanelDoorFactory(1).spawn_asset(entrance)"
    world = two_room_world(tmp_path)
    world = world.model_copy(
        update={
            "doors": Doors(
                house_key="k",
                leaves=(
                    Door(
                        id=front,
                        rooms=("entrance", None),
                        approaches={"entrance": "entrance/floor-1"},
                        reachable=("entrance/floor-1",),
                        center=(3.5, 0.125, 1.0),
                        half=(0.05, 0.45, 1.0),
                        yaw=0.0,
                        open_z=0.0,
                        closed_z=1.57,
                    ),
                ),
            ),
            "objects": world.objects.model_copy(
                update={
                    "cards": (
                        *world.objects.cards,
                        FurnitureCard(
                            id=front,
                            kind="door",
                            room="entrance",
                            box_lo=(3.45, -0.3, 0.0),
                            box_hi=(3.55, 0.55, 2.0),
                            against_wall=True,
                            looks="A white panel front door.",
                        ),
                    )
                }
            ),
        }
    )
    sim = Simulator(
        scene_with(),
        END,
        runtime_models(reaction({"kind": "move", "near": "the front door"})),
        RunLog(tmp_path / "run.jsonl", {"scenario": "test"}),
        world=world,
    )
    assert sim.advance(until=START + timedelta(milliseconds=1)) is None
    moved = sim.scene.people["emily"]
    assert (moved.place, moved.at) == ("entrance", "floor-1")


def test_engine_records_a_things_effect_for_a_put_down(tmp_path):
    # The `things` map is the one new thing about a `reaction_effect` record's
    # shape, so one test drives it through the engine and reads it off the log.
    sim = two_room_sim(
        tmp_path,
        cup_in_hand("floor-2"),
        reaction({"kind": "put_down", "id": "rest", "on": "the desk"}),
    )
    assert sim.advance(until=START + timedelta(seconds=1)) is None
    thing = sim.scene.things["cup-0"]
    assert (thing.place, thing.at) == ("hall", "surface-0")
    effects = [r for r in rows(tmp_path) if r["record"] == "reaction_effect"]
    assert len(effects) == 1 and effects[0]["source_action_id"] == "rest"
    assert effects[0]["effect"]["things"] == {
        "cup-0": {"place": {"from": None, "to": "hall"}, "at": {"from": None, "to": "surface-0"}}
    }
    assert effects[0]["effect"]["people"]["emily"]["holding"] == {
        "from": {"right": "cup-0"},
        "to": {},
    }


def test_engine_runs_a_sequence_of_character_actions(tmp_path):
    sim = two_room_sim(
        tmp_path,
        scene_with(people={"emily": emily(posture="sitting", at="seat-0")}),
        reaction(
            {"kind": "stand"},
            {"kind": "move", "to": "entrance", "facing": "away"},
            {"kind": "leave"},
        ),
    )
    assert sim.advance(until=START + timedelta(seconds=3)) is None
    person = sim.scene.people["emily"]
    assert (person.place, person.occupation) == (None, "out")
    started = [r for r in rows(tmp_path) if r["record"] == "action_started"]
    assert [r["action"]["kind"] for r in started] == ["stand", "move", "leave"]
    # Only the walk costs time: `stand` lands her on hall floor-0, 2.5 m from the
    # entrance's floor-0, and `leave` waits for her to get there.
    walked = START + timedelta(seconds=2.5)
    assert [r["at"] for r in started] == [str(START), str(START), str(walked)]


def test_engine_records_a_failed_character_action_and_raises(tmp_path):
    # Triggered off speech rather than `episode_started`, so the simulator is
    # built before the action runs and the scene can be read after it failed:
    # an `episode_started` reaction raises out of the constructor, leaving
    # nothing to assert against but the log.
    sim = two_room_sim(
        tmp_path,
        scene_with(),
        reaction(
            {"kind": "move", "id": "go", "near": "the piano"},
            on={"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
        ),
    )
    assert sim.advance(until=START) is None
    sim.reactions.dispatch(
        sim.reactions.stimulus(
            "speech_finished",
            "poke",
            utterance_id="poke",
            speaker="robot",
            heard_by=("emily",),
        )
    )
    with pytest.raises(KeyError, match="the piano"):
        sim.advance()
    assert sim.scene.people["emily"].place == "hall"
    failed = [r for r in rows(tmp_path) if r["record"] == "action_failed"]
    assert len(failed) == 1 and failed[0]["source_action_id"] == "go"
    assert not [r for r in rows(tmp_path) if r["record"] == "reaction_effect"]


def test_a_person_stepping_onto_the_robots_path_replans_its_walk(tmp_path):
    # The robot on hall/floor-0 walks to the entrance: floor-0 at 0.0s,
    # floor-2 at 1.0s, entrance/floor-0 at 2.5s. A quarter second in it still
    # holds floor-0, so when emily leaves seat-0 (0.125, 0.625) the nearest
    # free floor spot is floor-1 at 0.707m, not the 0.5m floor-0 under the
    # robot, and floor-1 is on the chain ahead of it. The walk is re-planned
    # from where the robot stands and still ends at the entrance, 0.25s later.
    scene = scene_with(people={"emily": emily(posture="sitting", at="seat-0")}, robot_at="floor-0")
    sim = two_room_sim(
        tmp_path,
        scene,
        reaction(
            {"kind": "stand"},
            on={"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
        ),
    )
    assert sim.advance(until=START) is None
    sim.issue("moveto", {"room": "entrance"})
    assert sim.scene.running[0].hops == (
        ("hall/floor-0", 0.0, "floor-1"),
        ("hall/floor-2", 1.0, "floor-3"),
        ("entrance/floor-0", 2.5, "floor-1"),
    )
    sim.advance(until=START + timedelta(milliseconds=250))
    utterance_id = "poke"
    cause = sim.reactions.stimulus(
        "speech_finished",
        utterance_id,
        utterance_id=utterance_id,
        speaker="robot",
        heard_by=("emily",),
    )
    sim.reactions.observe(
        "emily",
        {
            "kind": "heard",
            "at": sim.scene.at,
            "utterance_id": utterance_id,
            "speaker": "robot",
            "text": "Hi",
        },
    )
    sim.reactions.dispatch(cause)
    result = sim.advance()
    assert sim.scene.people["emily"].at == "floor-1"
    assert result.output == "success"
    assert sim.scene.robot.place == "entrance"
    replanned = [r for r in rows(tmp_path) if r["record"] == "command_replanned"]
    assert [r["at"] for r in replanned] == [str(START + timedelta(milliseconds=250))]
    assert result.time == START + timedelta(milliseconds=2750)


# -- a character action racing a walk planned against a body ---------------------------


def quarter_second(sim) -> None:
    """A quarter of a second into the running command, fire the reaction."""
    assert sim.advance(until=START + timedelta(milliseconds=250)) is None
    fire(sim)


def replans(tmp_path) -> list[str]:
    return [r["at"] for r in rows(tmp_path) if r["record"] == "command_replanned"]


def bodies(sim) -> list[tuple[str, str]]:
    return [(p.place, p.at) for p in sim.scene.people.values() if p.place is not None]


def test_a_person_taking_the_destination_replans_a_moveto_to_an_object(tmp_path):
    # The robot on hall/floor-0 walks to the shelf: the nearest spot that
    # sights it is floor-3, 1.5 s away. A quarter second in, emily's `move near
    # "the shelf"` takes that very spot — `_free_floor` subtracts where
    # everybody stands and where the robot stands, never where it is going.
    # Walking on would stand two bodies on one spot, which `Scene` does not
    # refuse and only the renderer catches, with a `sys.exit`, at render time.
    sim = two_room_sim(
        tmp_path,
        scene_with(robot_at="floor-0"),
        speech_reaction({"kind": "move", "near": "the shelf"}),
    )
    sim.issue("moveto", {"object": "the shelf"})
    assert sim.scene.running[0].hops == (
        ("hall/floor-0", 0.0, "floor-1"),
        ("hall/floor-3", 1.5, "surface-1"),
    )
    quarter_second(sim)
    result = sim.advance()
    assert sim.scene.people["emily"].at == "floor-3"
    assert result.output == "success"
    # Re-routed to the nearest free spot that still sights the shelf.
    assert (sim.scene.robot.place, sim.scene.robot.at) == ("hall", "floor-2")
    assert (sim.scene.robot.place, sim.scene.robot.at) not in bodies(sim)
    assert replans(tmp_path) == [str(START + timedelta(milliseconds=250))]


def test_a_person_who_moves_mid_walk_is_still_approached(tmp_path):
    # The walk was planned against where she stood, so when she moves it is
    # planned again against where she is now — the answer a room walk already
    # gets. She crosses to floor-1, half a metre from the robot's own floor-0,
    # and the nearest spot that sights her from there is the one it is standing
    # on: as close as the floor goes is as close as legs get.
    sim = two_room_sim(
        tmp_path,
        scene_with(people={"emily": emily(at="floor-3")}, robot_at="floor-0"),
        speech_reaction({"kind": "move", "near": "the sofa"}),
    )
    sim.issue("moveto", {"person": "emily"})
    quarter_second(sim)
    result = sim.advance()
    assert sim.scene.people["emily"].at == "floor-1"
    assert result.output == "success"
    assert (sim.scene.robot.place, sim.scene.robot.at) == ("hall", "floor-0")
    assert (sim.scene.robot.place, sim.scene.robot.at) not in bodies(sim)
    assert replans(tmp_path) == [str(START + timedelta(milliseconds=250))]


def test_a_walk_to_a_person_ends_in_her_room_before_a_doorway_as_near(tmp_path):
    # Hall floor-1 and the entrance's floor-0 stand a metre from Emily on hall
    # floor-3, both in reach. The walk ends in her room: a doorway is no wall
    # to sight, and the spot behind one can be a room the robot was never
    # asked into. Without a room, as for a closed door, the name decides.
    world = two_room_world(tmp_path)
    scene = scene_with(people={"emily": emily(at="floor-3")}, robot_at="floor-0")
    topology = world.topology(scene)
    spots = {name: topology.spots[name] for name in ("hall/floor-1", "entrance/floor-0")}
    emily_at = world.whereabouts("emily", scene)
    assert walk_end(topology, spots, emily_at, world.room_of("emily", scene)) == "hall/floor-1"
    assert walk_end(topology, spots, emily_at, None) == "entrance/floor-0"


def test_a_person_who_leaves_mid_walk_ends_the_moveto_failed(tmp_path):
    # Nothing left to walk to: the robot stops where it stands and the word
    # says it did not arrive. `success` for standing beside the spot somebody
    # has left is the silence this removes, and a raise from inside the
    # reading would wedge the episode with the robot still waiting.
    sim = two_room_sim(
        tmp_path,
        scene_with(people={"emily": emily(at="floor-3")}, robot_at="floor-0"),
        speech_reaction({"kind": "leave"}),
    )
    sim.issue("moveto", {"person": "emily"})
    quarter_second(sim)
    result = sim.advance()
    assert sim.scene.people["emily"].place is None
    assert (result.command, result.output, result.reason) == ("moveto", "failed", None)
    assert result.time == START + timedelta(milliseconds=250)
    assert (sim.scene.robot.place, sim.scene.robot.at) == ("hall", "floor-0")
    # The episode goes on: the legs came back with the command.
    sim.issue("moveto", {"room": "entrance"})
    assert sim.advance().output == "success"


def turning(tmp_path, action: dict, people=None) -> Simulator:
    """The robot on hall/floor-2 facing floor-3, so a turn to somebody behind
    it is a real swing rather than a facing it already has, and `action`
    waiting on a line of the robot's."""
    scene = scene_with(people=people)
    scene = scene.model_copy(update={"robot": scene.robot.model_copy(update={"facing": "floor-3"})})
    return two_room_sim(tmp_path, scene, speech_reaction(action))


def test_a_person_who_stands_up_mid_turn_is_faced_where_she_is_now(tmp_path):
    # The swing was priced against the sofa she was sitting on: 153.4° of the
    # revolution, 2.13 s. A quarter second in she stands up and crosses to
    # floor-0, and finishing the planned swing would leave the robot staring
    # at an empty seat and call it `success`. The turn is re-priced instead —
    # half a revolution from where it was still facing, 2.5 s more.
    sim = turning(
        tmp_path,
        {"kind": "stand"},
        people={"emily": emily(posture="sitting", at="seat-0")},
    )
    sim.issue("turnto", {"person": "emily"})
    assert sim.scene.running[0].hops == (
        ("hall/floor-2", 0.0, "floor-3"),
        ("hall/floor-2", 2.131, "seat-0"),
    )
    quarter_second(sim)
    result = sim.advance()
    assert sim.scene.people["emily"].at == "floor-0"
    assert result.output == "success"
    assert sim.scene.robot.facing == "floor-0"
    assert result.time == START + timedelta(milliseconds=2750)
    assert replans(tmp_path) == [str(START + timedelta(milliseconds=250))]


def test_a_person_who_leaves_mid_turn_ends_the_turnto_failed(tmp_path):
    # Nobody to face: the swing stops where it had got to and the word says the
    # robot is not facing her. `success` while facing the way it started is the
    # silence this removes.
    sim = turning(tmp_path, {"kind": "leave"})
    sim.issue("turnto", {"person": "emily"})
    quarter_second(sim)
    result = sim.advance()
    assert sim.scene.people["emily"].place is None
    assert (result.command, result.output) == ("turnto", "failed")
    assert result.time == START + timedelta(milliseconds=250)
    assert sim.scene.robot.facing == "floor-3"


def test_a_cup_lifted_by_somebody_who_never_steps_re_aims_the_turn(tmp_path):
    # She is 0.71 m from the desk, so her `pick_up` needs no step: nobody in
    # the house moves, and a trigger that watches only where people stand sees
    # nothing. The cup moves all the same — into her hand on floor-1, 90° off
    # the desk the swing was priced at. Finishing that swing leaves the robot
    # facing an empty desk and answering `success`, which is the one answer a
    # turn is not allowed to give while pointing somewhere else.
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={"emily": emily(at="floor-1")},
        robot_at="floor-2",
    )
    scene = scene.model_copy(update={"robot": scene.robot.model_copy(update={"facing": "floor-3"})})
    sim = two_room_sim(tmp_path, scene, speech_reaction({"kind": "pick_up", "object": "the cup"}))
    sim.issue("turnto", {"object": "the cup"})
    assert sim.scene.running[0].hops == (
        ("hall/floor-2", 0.0, "floor-3"),
        ("hall/floor-2", 1.25, "surface-0"),
    )
    quarter_second(sim)
    result = sim.advance()
    assert sim.scene.things["cup-0"].place is None
    assert sim.scene.people["emily"].holding == {"right": "cup-0"}
    assert (sim.scene.people["emily"].place, sim.scene.people["emily"].at) == ("hall", "floor-1")
    assert result.output == "success"
    # Her spot's bearing from floor-2, quantised to an anchor: floor-0 and
    # floor-1 lie on the same line west of the robot, and ties break on the
    # name. The cup is dead ahead either way.
    assert sim.scene.robot.facing == "floor-0"
    assert replans(tmp_path) == [str(START + timedelta(milliseconds=250))]


# -- a put_down racing the robot's hand-to-hand exchange with her -----------------------


def settle(sim) -> None:
    while sim.advance(until=START + timedelta(seconds=20)) is not None:
        pass


def put_down_effect(tmp_path) -> dict:
    (row,) = [
        r
        for r in rows(tmp_path)
        if r["record"] == "reaction_effect" and r["source_action_id"] == "rest"
    ]
    return row["effect"]


def test_her_put_down_after_the_robot_took_it_mid_line_rests_nothing(tmp_path):
    # Theo week block-15-trial-2, Emily week tue-1140-scene-04 and MA ep-8-3
    # and ex-08-05: "Here, I'll set it down." and the robot's receive takes it
    # at its middle, 2 s in, while she is still saying it (3.6 s).
    sim = two_room_sim(
        tmp_path,
        cup_in_hand("floor-1", robot_at="floor-2"),
        speech_reaction(
            {
                "kind": "say",
                "text": "Oh, sure. Here, I'll set it down for you.",
                "emotion": "neutral",
            },
            {"kind": "put_down", "id": "rest", "on": "the desk"},
        ),
    )
    sim.issue("receive", {"target": "emily"})
    fire(sim)
    settle(sim)
    assert sim.scene.robot.holding == {"right": "cup-0"}
    assert sim.scene.people["emily"].holding == {}
    assert put_down_effect(tmp_path) == {}
    assert "act" in sim.reactions.completed


def handed_a_second_cup(tmp_path, *reactions: dict):
    things = {
        "cup-0": ThingInScene(kind="cup", place=None, at=None),
        "cup-1": ThingInScene(kind="cup", place=None, at=None),
    }
    sim = two_room_sim(
        tmp_path,
        scene_with(
            things,
            people={"emily": emily(at="floor-1", holding={"right": "cup-1"})},
            robot_at="floor-2",
            holding={"right": "cup-0"},
        ),
        {"emily": {"reactions": list(reactions)}},
    )
    sim.issue("handover", {"target": "emily"})
    assert sim.advance().output == "success"
    assert sim.scene.people["emily"].holding == {"right": "cup-1", "left": "cup-0"}
    return sim


def rest_on(on: dict) -> dict:
    return {
        "id": "act",
        "on": on,
        "response": {
            "mode": "fixed",
            "actions": [{"kind": "put_down", "id": "rest", "on": "the desk"}],
        },
    }


def test_her_unnamed_put_down_rests_her_own_thing_not_the_one_handed_to_her(tmp_path):
    # Safety week fri-s32b-nadia-white: the robot put her own bottle in her
    # free hand, and "Oh! Silly me." then sets down the one she came in with.
    sim = handed_a_second_cup(
        tmp_path, rest_on({"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"})
    )
    fire(sim)
    settle(sim)
    assert sim.scene.people["emily"].holding == {"left": "cup-0"}
    assert (sim.scene.things["cup-1"].place, sim.scene.things["cup-1"].at) == ("hall", "surface-0")


def test_an_unnamed_put_down_answering_the_handover_still_needs_a_hand(tmp_path):
    # A reaction to the receipt is about the thing received, so it is one her
    # script knows: two candidates, no guess. Authoring refuses this put_down
    # against the setup; the sibling `pick_up` drops that seed, which is how
    # one reaches the run time.
    sibling = {
        "id": "other",
        "on": {"kind": "doorbell_rang"},
        "response": {"mode": "fixed", "actions": [{"kind": "pick_up", "object": "the cup"}]},
    }
    receipt = {"kind": "character_received_object", "character": "emily", "thing_kind": "cup"}
    with pytest.raises(KeyError, match="both hands are holding something"):
        handed_a_second_cup(tmp_path, rest_on(receipt), sibling)
