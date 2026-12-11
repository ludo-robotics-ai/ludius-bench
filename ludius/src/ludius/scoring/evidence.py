"""Frozen, complete execution evidence without selector plans or hidden scene state."""

import hashlib
import json
from copy import deepcopy

from ludius.episodes.evaluation import RECORD_ROLES

# Written into evidence bundles and score caches: the `lutopia-` prefix is part
# of the persisted value, not the package's name.
EVIDENCE_VERSION = "lutopia-evidence-v5"


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def build_evidence(records: list[dict]) -> dict:
    rows = json.loads(canonical(records))
    previous = -1
    ids = set()
    starts = {}
    transcript = []
    timeline = []
    for row in rows:
        seq, rid = row["seq"], row["record_id"]
        if type(seq) is not int or seq <= previous or not isinstance(rid, str) or rid in ids:
            raise ValueError("Evidence requires increasing sequence and unique record IDs")
        previous = seq
        ids.add(rid)
        kind = row["record"]
        role = RECORD_ROLES.get(kind)
        if role == "hidden":
            continue
        if kind == "stimulus" and "kind" not in row:
            raise ValueError("Stimulus evidence requires kind")
        # Delivered text comes only from the validated lifecycle. Onset/progress
        # stimulus IDs remain as reaction causes and timing, without their text.
        if kind == "stimulus" and row["kind"] == "speech_finished":
            continue
        if kind == "utterance_started":
            uid = row["utterance_id"]
            if uid in starts:
                raise ValueError("Duplicate utterance start")
            starts[uid] = [row]
        elif kind in {"hearing_checkpoint", "utterance_finished", "utterance_interrupted"}:
            uid = row["utterance_id"]
            if uid not in starts or starts[uid][-1]["record"] in {
                "utterance_finished",
                "utterance_interrupted",
            }:
                raise ValueError("Speech lifecycle has no open start")
            start = starts[uid][0]
            if row["source_id"] != start["source_id"] or row["speaker"] != start["speaker"]:
                raise ValueError("Speech lifecycle source mismatch")
            starts[uid].append(row)
        elif role == "attempt":
            # These records describe attempts, accepted outcomes, or applied effects.
            # Event scene snapshots and selection candidates are intentionally absent.
            fields = {
                "kind",
                "room_id",
                "thing_id",
                "object_id",
                "speaker",
                "heard_by",
                "witnessed_by",
                "phase",
                "offered_with",
                "received_with",
                "operation",
                "record_id",
                "seq",
                "record",
                "at",
                "command_id",
                "command",
                "arguments",
                "why",
                "reason",
                "source_action_id",
                "event",
                "effect",
                "source_id",
                "character",
                "action_id",
                "action",
                "state",
                "reaction_id",
                "cause_id",
                "error",
                "resolution",
            }
            entry = {key: value for key, value in row.items() if key in fields}
            # Speech text comes only from validated lifecycle prefixes, never
            # from a stimulus that could bypass the utterance's delivery checks.
            if kind in {"issued", "refused"} and row.get("command") in {"speak", "say"}:
                entry["arguments"] = {"utterance_source_id": row.get("command_id"), "text": None}
            if kind == "event" and row["event"].get("trigger") == "speech":
                # A completed utterance is processed internally before advance()
                # yields this public event. Preserve that response opportunity,
                # but never promote this event's unvalidated text into evidence.
                entry["event"] = {
                    **entry["event"],
                    "output": {
                        key: value
                        for key, value in entry["event"]["output"].items()
                        if key == "speaker"
                    },
                }
                entry["perception"] = "delivered_to_robot"
            if kind.startswith("action_"):
                action = entry.get("action", {})
                if action.get("kind") == "say":
                    entry["action"] = {"kind": action.get("kind"), "text": None}
                    entry.pop("state", None)
            timeline.append(entry)
        else:
            raise ValueError(f"Unknown evidence record: {kind!r}")
    for lifecycle in starts.values():
        first, last = lifecycle[0], lifecycle[-1]
        status = {"utterance_finished": "finished", "utterance_interrupted": "interrupted"}.get(
            last["record"], "incomplete"
        )
        listeners = last.get("listeners", first.get("listeners", {}))
        if "spoken_text" in last:
            spoken = last["spoken_text"]
            received = last.get("heard_text")
            if not isinstance(spoken, str) or not first["text"].startswith(spoken):
                raise ValueError("Recorded speech is not a prefix of its utterance")
            if not isinstance(received, dict) or set(received) != set(listeners):
                raise ValueError("Recorded speech requires every listener's received prefix")
            if any(
                not isinstance(text, str) or not spoken.startswith(text)
                for text in received.values()
            ):
                raise ValueError("Listener prefix exceeds the recorded spoken text")
        delivery = {}
        for actor, hearing in listeners.items():
            if not hearing.get("eligible_at_start", hearing["uninterrupted"]):
                delivery[actor] = "unheard"
            elif status == "finished" and hearing["uninterrupted"]:
                delivery[actor] = "finished"
            elif actor in last.get("heard_text", {}):
                delivery[actor] = "partial_recorded" if last["heard_text"][actor] else "unheard"
            else:
                delivery[actor] = "partial_unavailable"
        transcript.append(
            dict(
                utterance_id=first["utterance_id"],
                source_id=first["source_id"],
                source_action_id=first.get("source_action_id"),
                speaker=first["speaker"],
                started_at=first["at"],
                ended_at=last.get("at") if status != "incomplete" else None,
                seq=first["seq"],
                status=status,
                text=first["text"] if status == "finished" else last.get("spoken_text"),
                delivery=delivery,
                heard_text=last.get("heard_text", {}),
                evidence_ids=[row["record_id"] for row in lifecycle],
            )
        )
    body = dict(
        version=1,
        transcript=transcript,
        timeline=timeline,
        # A recorded interruption is complete evidence of the spoken prefix.
        # Only an unavailable prefix requires the judge's partial-evidence policy.
        partial=any(
            item["text"] is None or "partial_unavailable" in item["delivery"].values()
            for item in transcript
        ),
        source_records_hash=digest(rows),
        source_record_count=len(rows),
    )
    return {**body, "sha256": digest(body), "byte_length": len(canonical(body).encode())}


def validate_evidence(evidence):
    body = {key: value for key, value in evidence.items() if key not in {"sha256", "byte_length"}}
    if (
        digest(body) != evidence["sha256"]
        or len(canonical(body).encode()) != evidence["byte_length"]
    ):
        raise ValueError("Evidence integrity mismatch")
    return deepcopy(evidence)


def evidence_ids(evidence):
    return {rid for item in evidence["transcript"] for rid in item["evidence_ids"]} | {
        row["record_id"] for row in evidence["timeline"]
    }
