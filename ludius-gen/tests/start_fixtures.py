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
