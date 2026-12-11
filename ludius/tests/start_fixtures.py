"""Build native start reactions for hand-authored runtime fixtures."""

from copy import deepcopy

from ludius.episodes.reactions import UserModel


def combine_models(first, second):
    result = {
        owner: model.model_dump(mode="json") if isinstance(model, UserModel) else deepcopy(model)
        for owner, model in first.items()
    }
    for owner, model in second.items():
        model = model.model_dump(mode="json") if isinstance(model, UserModel) else deepcopy(model)
        if owner in result:
            # Existing reply rules keep their indices for fixture edits.
            result[owner]["reactions"] = model["reactions"] + result[owner]["reactions"]
        else:
            result[owner] = model
    return result


def runtime_models(models):
    return {owner: UserModel.model_validate(model) for owner, model in models.items()}


def initial_models(person, text, emotion="neutral", *, action_id="initial-instruction-say"):
    """One fixed opening line, the way a scenario file spells it.

    The runtime tests build hand-authored episodes and need the loader's shape
    for an opening, not the generator's code: how the generator writes one is
    its own business, and a test that imported it would tie the runtime suite
    to a folder the runtime never reads. `runtime_models` validates the shape,
    so a drift from the schema fails here rather than silently."""
    return {
        person: {
            "reactions": [
                {
                    "id": "initial-instruction",
                    "on": {"kind": "episode_started"},
                    "response": {
                        "mode": "fixed",
                        "actions": [
                            {"id": action_id, "kind": "say", "text": text, "emotion": emotion}
                        ],
                    },
                }
            ]
        }
    }
