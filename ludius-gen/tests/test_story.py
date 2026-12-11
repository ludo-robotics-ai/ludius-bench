from copy import deepcopy

import pytest
from ludius.hours import WEEKDAYS
from seed0 import specs, world

from ludius_gen.knowledge.schema import catalogue
from ludius_gen.schema import Item
from ludius_gen.week.story import (
    StoryPlan,
    bind_story,
    place_story,
    review_week,
    validate_plan,
)


def planned_world():
    w = world()
    events = [
        dict(
            id=d,
            day=d,
            start=420,
            end=1380,
            blocks=catalogue().codes,
            people=list(w.residents),
            premise="Household breakfast and planning",
            grounding="Residents are home before work",
            after=[],
        )
        for d in WEEKDAYS
    ]
    w.story_plan = validate_plan(
        StoryPlan(overview="Everyday household activities", events=events), w, 1
    )
    return w


def scene(w, name, minute):
    s = next(s for s in specs() if s.block == "02")
    s.id = name
    s.story_event = "mon"
    s.story_start = minute
    return s


def test_plan_rejects_unknown_people_and_reverse_causality():
    w = planned_world()
    bad = deepcopy(w.story_plan)
    bad["events"][0]["after"] = ["tue"]
    with pytest.raises(ValueError, match="predecessor"):
        validate_plan(StoryPlan.model_validate(bad), w, 1)
    bad["events"][0]["after"] = []
    bad["events"][0]["people"] = ["unregistered"]
    with pytest.raises(ValueError, match="unknown people"):
        validate_plan(StoryPlan.model_validate(bad), w, 1)


def test_plan_binding_rejects_unplanned_scene():
    w = planned_world()
    s = scene(w, "probe", 440)
    s.story_event = "invented"
    with pytest.raises(ValueError, match="story_event"):
        bind_story([s], w.story_plan)


def test_story_times_follow_causality_and_do_not_overlap():
    w = planned_world()
    a, b, c = [scene(w, n, t) for n, t in [("plant", 440), ("payoff", 440), ("later", 1000)]]
    a.plants = [Item("preference", w.a, "drink")]
    b.needs = a.plants[:]
    place_story([b, c, a], w)
    assert a.window[1] <= b.window[0]
    assert c.window[0] == 1000
    assert len({a.window, b.window, c.window}) == 3


def test_story_refuses_memory_from_later_day():
    w = planned_world()
    a, b = scene(w, "plant", 440), scene(w, "payoff", 480)
    a.story_event = "tue"
    a.plants = [Item("preference", w.a, "drink")]
    b.needs = a.plants[:]
    with pytest.raises(ValueError, match="cannot be scheduled"):
        place_story([a, b], w)


class Reviewer:
    def __init__(self, data):
        self.data = data

    def json_call(self, *args, **kwargs):
        return self.data


def test_reviewer_verdict_is_returned_and_a_contradictory_one_refused():
    w = planned_world()
    s = scene(w, "probe", 440)
    data = dict(
        accepted=False,
        issues=[dict(episode_ids=["probe"], evidence="repeated wording", fix="use persona style")],
    )
    assert review_week(Reviewer(data), w, [s]) == data
    data["accepted"] = True
    with pytest.raises(ValueError, match="contradicts"):
        review_week(Reviewer(data), w, [s])


def test_plan_rejects_events_without_room_for_their_blocks():
    w = planned_world()
    bad = deepcopy(w.story_plan)
    bad["events"][0]["end"] = bad["events"][0]["start"] + 40
    with pytest.raises(ValueError, match="crowded event"):
        validate_plan(StoryPlan.model_validate(bad), w, 5)


def test_plan_rejects_two_events_on_one_day_that_overlap():
    w = planned_world()
    bad = deepcopy(w.story_plan)
    extra = {**bad["events"][0], "id": "mon-evening", "start": 1200, "blocks": ["02"]}
    bad["events"].append(extra)
    with pytest.raises(ValueError, match="must not overlap"):
        validate_plan(StoryPlan.model_validate(bad), w, 1)
