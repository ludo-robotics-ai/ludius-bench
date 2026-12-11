"""Initial instruction seeds use the same reaction data as final episodes."""


def initial_models(person, text, emotion="neutral", *, action_id="initial-instruction-say"):
    return {
        person: {
            "reactions": [
                {
                    "id": "initial-instruction",
                    "on": {"kind": "episode_started"},
                    "response": {
                        "mode": "fixed",
                        "actions": [
                            {
                                "id": action_id,
                                "kind": "say",
                                "text": text,
                                "emotion": emotion,
                            }
                        ],
                    },
                }
            ]
        }
    }


def doorbell_models(ringer):
    """The planned ring: an opening reaction of a character out of the house."""
    return {
        ringer: {
            "reactions": [
                {
                    "id": "doorbell-ring",
                    "on": {"kind": "episode_started"},
                    "response": {
                        "mode": "fixed",
                        "actions": [{"id": "doorbell-ring-action", "kind": "ring_doorbell"}],
                    },
                }
            ]
        }
    }


def _initial(models):
    lines = [
        (owner, action)
        for owner, model in models.items()
        for rule in model["reactions"]
        if rule["on"]["kind"] == "episode_started" and rule["response"]["mode"] == "fixed"
        for action in rule["response"]["actions"]
        if action["kind"] == "say"
    ]
    if len(lines) != 1:
        raise ValueError(
            "source episode requires exactly one fixed initial instruction: one person opens "
            "with one episode_started say; requests from several people go in that one line"
        )
    return lines[0]


def initial_owner(models):
    return _initial(models)[0]


def initial_action(models):
    return _initial(models)[1]
