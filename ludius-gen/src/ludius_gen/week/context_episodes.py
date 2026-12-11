"""Unscored context scenes reveal facts without assessing the robot's reply."""

from ludius_gen.initial_reactions import initial_action, initial_models
from ludius_gen.schema import EpisodeSpec, GradingSpec, Item, OnScene
from ludius_gen.week.calendar import available


def introduction(world):
    """Choose an awake resident at home on Monday morning; reserve the first slot."""
    for start in range(6 * 60, 12 * 60, 20):
        for name, person in world.residents.items():
            if person.is_outsider:
                continue
            spec = EpisodeSpec(
                id="robot-unboxing",
                block="",
                case="",
                room="living-room",
                robot_faces=name,
                present=[OnScene(person=name)],
                grading=GradingSpec(
                    block="",
                    block_name="Unscored context",
                    case="",
                    mechanism="unscored",
                    hard_axis="control",
                ),
                user_models=initial_models(
                    name,
                    f"Hello! I have just unboxed you. Welcome to our home. "
                    f"I'm {person.name.title()}, I'm {person.age} years old, "
                    f"and my occupation is {person.occupation}. It's nice to meet you.",
                    "neutral",
                ),
                plants=[Item("identity", name)],
                scored=False,
                starts_week=True,
                day="mon",
                window=(start, start + 20),
            )
            if available(spec, world, "mon", start, start + 20):
                world.week_start_minute = start + 20
                world.introductory_context = {
                    "episode": spec.id,
                    "person": name,
                    "text": initial_action(spec.user_models)["text"],
                    "day": "mon",
                    "window": spec.window,
                    "scored": False,
                }
                return spec
    raise ValueError("No resident is awake and at home on Monday morning for unboxing")
