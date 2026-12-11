"""Join factual command targets to their later records without changing raw evidence."""


def contextual_records(records):
    commands = {}
    result = []
    for record in records:
        event = record.get("event", {})
        command_id = record.get("command_id", event.get("command_id"))
        if command_id is None:
            result.append(record)
            continue
        context = commands.setdefault(command_id, {})
        if record["record"] == "issued" and "room" in record["arguments"]:
            context["room_id"] = record["arguments"]["room"]
        if record["record"] == "issued" and record["arguments"].get("point") is not None:
            context["point"] = record["arguments"]["point"]
        if record["record"] == "command_started":
            for field in ("object_id", "character", "room_id"):
                if field in record:
                    context[field] = record[field]
        effect = record.get("effect", {})
        if record["record"] == "effect_applied":
            things = effect.get("things", {})
            if len(things) == 1:
                object_id, change = next(iter(things.items()))
                context["object_id"] = object_id
                place = change["to"]["place"] or change["from"]["place"]
                if place is not None:
                    context["room_id"] = place
            rooms = effect.get("rooms", {})
            if len(rooms) == 1:
                context["room_id"] = next(iter(rooms))
        result.append({**context, **record})
    return result
