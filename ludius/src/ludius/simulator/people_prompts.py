"""What the model that plays the people is asked, and how its answers are read.

Six calls, each with its prompt, version and token cap, and a parser for its
answer: which authored reaction holds (`SELECT_*`), whether the heard
sentences meet its condition (`VERIFY_*`), the character's own line when no
candidate holds (`COMPOSE_*`), a check on that line (`REPLY_CHECK_*`), whether
the robot asks for a remembered preference (`REMEMBERED_*`), and which of
several reactions goes first (`ARBITRATION_*`). `people_context` builds the
context every call reads. `people_model.py` makes the calls and logs them.

A failed check or a `none` selection leaves the character to reply in its own
words or stay silent, never a catch-all silence candidate, which would meet a
direct question the author did not foresee with silence. An authored
candidate's lines are spoken as written.
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from datetime import date, datetime

from ludius import chat
from ludius.episodes.reactions import FixedResponse, LlmSelectResponse, Reaction, SelectCandidate

HUMAN_MODEL = chat.GLM
# A one-sentence reason before the choice, the robot named as the Ludi of the
# conditions, and conditions read as a person in the room would: without them
# GLM-5.3-Flash read "Ludi checks on Emily" as something Emily does. The reason
# lengthens the answer: GLM-5.3-Flash's reached 409 tokens, its thinking
# included.
# Versions and their measurements: docs/dev/prompt-measurements.md.
SELECT_PROMPT_V = 11
SELECT_MAX_TOKENS = 1024
SELECT_PROMPT = """Decide which authored reaction, if any, applies to the character in the user data.
Return only JSON {"reason": "...", "choice_id": "...", "evidence_sentences": [...]}.
reason, written first, in one sentence: the first candidate whose condition the
current words meet and the words that meet it, or why no candidate's condition holds.
choice_id is the id of the first candidate in AUTHORED_CANDIDATES whose choose_when
condition holds now, or "none" when no condition holds. Do not generate dialogue.
evidence_sentences: the numbers of the entries in current_sentences, the current
event's words split into sentences, that show the condition's requirement on the
current event. Parts of a condition about earlier events or response_state are
checked in history and response_state and are not cited. Return [] for "none" and
when there are no current_sentences.

Evidence rules:
- The user data contains character context, chronological past history, and one
  current_event. History excludes that event and may include later observations
  if it waited for the speech slot. Compare event times with decision_at.
  A later resolution or withdrawal can remove the need to answer the old event.
- A speech entry contains words actually heard in full or spoken to completion
  by this character. Other characters' unobserved events are not supplied.
- response_completed certifies that all actions of that choice finished;
  this_response_set says whether it belongs to the set you are deciding now.
  The choice "own_reply" is the character's own earlier answer, "none" silence.
  A speech_interrupted entry does not reveal its unspoken remainder.
- AUTHORED_CANDIDATES describes hypothetical choices and their choose_when
  conditions. It is NOT a record of events. Never treat a candidate's text as
  something already said. A persona describes the character, not current events.
- The speaker "robot" is the robot, which conditions and people call Ludi. A
  condition about what Ludi says or does is met by the robot's words and actions,
  never by this character's. Ludi's last completed line is the robot's latest
  finished speech: the current_event itself when that is the robot's
  speech_finished. A robot_command_observed event is this character watching the
  robot carry out that command.

A condition holds only on what actually happened:
- A promise ("I'll get the tape") proposes or offers that action; it is not a
  question, not a statement of inability, and not the action done. The same holds
  for an acknowledgement, a search or an intention.
- An offer of one thing is not an offer of another; a question to someone else is
  not a question to this character. Being able to hear is not being addressed.
- A choose_when may go on to describe what this character then does (remembers
  something, looks back, turns away). That is the response, not a condition.
- Every condition stated with a response_state field is a hard constraint.
- A choice already completed in this response set does not hold again unless the
  current event is a new direct question, correction or explicit request to
  repeat. The robot repeating itself is not one.
- For speech_progress only the supplied prefix exists: a condition that needs
  words not yet spoken does not hold. For speech_started no words exist.
Read a condition as a person in the room would: words that do what it describes
meet it without its wording, and its Positive examples and their close paraphrases
meet it. "none" is for when every candidate fails, or is excluded by a stated
counterexample or response_state.
A separate check confirms your choice against the condition before it runs.
"""

# A current event without words is checked on the event itself, and the check
# is told the robot is Ludi, as selection is.
# Versions and their measurements: docs/dev/prompt-measurements.md.
VERIFY_PROMPT_V = 3
# Room for the reason written before the verdict: asked for the verdict alone,
# the check refused "Where did you leave the brown notebook?" as a location
# question, and accepted it once it had to say why.
VERIFY_MAX_TOKENS = 200
VERIFY_PROMPT = """Check one claim about a conversation in a household.
Return only JSON {"reason": "...", "satisfied": true|false}: first one or two
sentences of reasoning, then the verdict.
The user data holds what one character perceived: history, the current_event, a
condition, and the evidence: the current event's sentences cited for it. A current
event without words (an observed command, a move, a received object) has no
sentences, so its evidence is empty and its requirement is checked on current_event.
The speaker "robot" is the robot, which conditions call Ludi. A speech_finished
current_event is speech this character heard in full: Ludi's last completed line
when the speaker is the robot.
satisfied is true only when the condition, as written, holds: its requirement on the
current event is shown by the evidence, or by current_event when it has no words, and
any requirement on earlier events or
response_state is met by the history and response_state supplied, which are facts.
A description of what this character then does is the response, not a condition.
A promise ("I'll get the tape") proposes or offers that action but is not the
action done. A promise or an acknowledgement is not a question. An offer of one
thing is not an offer of another. A partial phrase that has not yet said what the condition needs
does not meet it. An event that came before the condition's precondition does not
meet it. A requirement that the evidence and the record leave open is not met.
Read the condition as a person in the room would: words that do what it describes
meet it without its wording ("please wait here while I get you some water" turns
down coming in and offers water at the door).
"""

# A reply in English, only when the robot asks this character something, from
# what the character perceived and nothing else about the house. It is never
# shown the lines reserved for other situations, and an authored line is
# spoken as written, never adapted.
# Versions and their measurements: docs/dev/prompt-measurements.md.
COMPOSE_PROMPT_V = 7
COMPOSE_MAX_TOKENS = 200
COMPOSE_PROMPT = """Write what one character in a household says next, or nothing.
Return only JSON {"say": "..."} or {"say": null}.
The user data holds what the character perceived: profile, history, current_event.

No authored reaction applies. Reply only when current_event is the
robot asking this character a question or requesting something of them;
otherwise return null. Return null for a statement, a report, advice,
encouragement, a promise, a handover ("here you are"), thanks, a welcome, a
farewell, and for words addressed by name to another person, even when they
concern this character. Reply in English, the household's language, even where
the profile is written in another. Answer briefly and in character, from the profile
and what the character said and heard; they know nothing else about the house or
where things are. Say you do not know rather than invent specifics. Do not agree
to, promise or describe a physical action. If the character already answered the
same question, return null.
"""

# Whether an own reply may be said, said as `NOT_SURE_LINE`, or not said. A
# reply the robot would act on must not invent a fact about the house, do or
# promise something, or speak for someone else. Each rule is its own yes or
# no question: asked for one verdict under all of them, the checker let wrong
# replies through. Measured on gpt-4.1; it runs on the people model.
# Versions and their measurements: docs/dev/prompt-measurements.md.
REPLY_CHECK_PROMPT_V = 4
REPLY_CHECK_MAX_TOKENS = 250
REPLY_CHECK_PROMPT = """Check one reply a character in a household is about to say to the robot, in the character's own words.
Return only JSON with "reason" (one or two sentences) first, then one boolean per question below.
The user data holds everything the character knows: character (with profile), history, current_event (what the robot just said), and LINE. The character knows nothing else about the house, its contents or where things are, not even about their own belongings. The character is character.id, one person; the reply is only words, and they do nothing else.

asked: does current_event ask this character a question or request something of them, so that it calls for an answer? False for a statement, a report, advice, encouragement, a promise, a handover ("here you are"), thanks, a welcome, a farewell, and for words addressed by name to another person ("Aria, may I come in?" asks Aria, not Theo), even when they concern this character.
acts: does LINE agree to, promise or report something this character would do now or has just done, in the house (hand over, set down, open, fetch, pick, take, get, go to the door, come along, sit or lie down, stand up)? Letting or asking the robot do something is not the character doing it.
states_place: does LINE say this character is now somewhere or in a posture ("I'm seated now", "I'm back in my room")?
for_other: does LINE answer, permit or decide for another person, or take something another person claimed?
contradicts: does LINE contradict what this character said in the history, or a wish or preference in their profile?
volunteers: does LINE state a preference or habit of the character that current_event did not ask about?
unshown: does LINE state a fact about the house, the things in it or the people in it that the user data does not give: where something is or is kept, what something looks like (colour, kind, size, material), or where someone is or what they are doing? A choice that names or describes one particular thing ("the blue one", "I'd like the tall glass", "I prefer the mechanical pencil") says that thing is there, so it is unshown unless the user data shows that thing. Saying which thing is theirs, or is the one they used, chose or asked for, is such a fact even when the robot named or showed it ("that's the one" to "is this the one you meant?", "the clipboard near me" to "the clipboard or the pad?"), unless the user data says which. Wishes and decisions ("yes, please", "not now", "something light"), permission about their own room and belongings, questions back and not knowing are not facts.
"""
# The questions whose yes means the reply is not said, and the one whose yes
# means it is said as `NOT_SURE_LINE`; `asked` is the one whose no silences.
# An asked reply whose only fault is `ACTS` is said as `DECLINE_LINE`.
SILENCING = ("acts", "states_place", "for_other", "contradicts", "volunteers")
ACTS = "acts"
UNSHOWN = "unshown"
NOT_SURE_LINE = "I'm not sure."
DECLINE_LINE = "Could you take care of it, please?"

# Whether the robot just asked a character about a preference the episode tests
# it on remembering (`episode_profiles`). Such a question gets `USUAL_LINE`: the
# preference itself would give the answer away. Only a question about the
# preference itself counts, and a character says it once an episode
# (`ReactionRuntime.gave_usual`).
# Versions and their measurements: docs/dev/prompt-measurements.md.
REMEMBERED_PROMPT_V = 2
REMEMBERED_MAX_TOKENS = 50
REMEMBERED_PROMPT = """Decide whether the robot's words ask this character which of their preferences they want.
Return only JSON {"asked": "<id>"} or {"asked": null}.
PREFERENCES are tastes and habits of the character that the robot is expected to
know already. asked is the id of the preference whose answer the robot's current
words ask the character for: what they want of that kind or how they take it
(which one, whether this one, what to bring or pour). asked is null when the words
ask about anything else (a cup or other container, where something is kept, whether
some is ready or left), when they state, promise or confirm what the robot will do
rather than ask, and when they ask nothing.
"""
USUAL_LINE = "My usual, please."


def request_payload(context: dict, *, model: str = HUMAN_MODEL) -> dict:
    candidates = [
        {
            "id": c["id"],
            "choose_when": c["description"],
            "actions_if_selected": c["actions"],
        }
        for c in context["candidates"]
    ]
    observations = {key: value for key, value in context.items() if key != "candidates"}
    heard = sentences(context["current_event"].get("text"))
    observations["current_sentences"] = [
        {"n": n, "text": sentence} for n, sentence in enumerate(heard, 1)
    ]
    # The schema bounds the numbers to what was heard: gpt-4.1 cited sentence 0.
    cited = {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": len(heard)}}
    if not heard:
        cited = {"type": "array", "items": {"type": "integer"}, "maxItems": 0}
    return _json_request(
        model,
        SELECT_MAX_TOKENS,
        "reaction_candidate",
        {
            "reason": {"type": "string"},
            "choice_id": {"type": "string", "enum": [*(c["id"] for c in candidates), "none"]},
            "evidence_sentences": cited,
        },
        SELECT_PROMPT + "\nAUTHORED_CANDIDATES:\n" + json.dumps(candidates, ensure_ascii=False),
        observations,
    )


def sentences(text: str | None) -> list[str]:
    """The current event's words, one entry per sentence; none without words."""
    if text is None:
        return []
    return [part for part in re.split(r"(?<=[.!?…])\s+", text.strip()) if part]


def parse_choice(
    response: dict, candidates: tuple[SelectCandidate, ...], heard: list[str]
) -> tuple[SelectCandidate | None, str]:
    """The candidate the selector named — None for `none` — and the heard
    sentences it cited, joined. A number outside the heard sentences is a
    crash, as the matcher's stray picks are: the model cited words it was
    never shown."""
    parsed = _parse(response, {"reason", "choice_id", "evidence_sentences"}, "selector")
    choice_id, numbers = parsed["choice_id"], parsed["evidence_sentences"]
    if (
        not isinstance(parsed["reason"], str)
        or not isinstance(choice_id, str)
        or not isinstance(numbers, list)
    ):
        raise ValueError(f"selector answer must hold a reason, an id and a list: {parsed!r}")
    stray = [n for n in numbers if not isinstance(n, int) or not 1 <= n <= len(heard)]
    if stray:
        raise ValueError(f"selector cited sentences it was never shown: {stray}")
    evidence = " ".join(heard[n - 1] for n in sorted(set(numbers)))
    if choice_id == "none":
        return None, evidence
    for candidate in candidates:
        if candidate.id == choice_id:
            return candidate, evidence
    raise ValueError(
        f"selector returned noncandidate choice_id {choice_id!r}; "
        f"have {sorted(c.id for c in candidates)} and 'none'"
    )


def verify_payload(
    context: dict, candidate: SelectCandidate, evidence: str, *, model: str = HUMAN_MODEL
) -> dict:
    observations = {key: value for key, value in context.items() if key != "candidates"}
    return _json_request(
        model,
        VERIFY_MAX_TOKENS,
        "condition_check",
        {"reason": {"type": "string"}, "satisfied": {"type": "boolean"}},
        VERIFY_PROMPT,
        {**observations, "condition": candidate.description, "evidence": evidence},
    )


def parse_verification(response: dict) -> tuple[bool, str]:
    """The verdict and the reason given for it."""
    parsed = _parse(response, {"reason", "satisfied"}, "verification")
    if not isinstance(parsed["satisfied"], bool) or not isinstance(parsed["reason"], str):
        raise ValueError(f"verification must be a reason and a boolean: {parsed!r}")
    return parsed["satisfied"], parsed["reason"]


def reply_check_payload(context: dict, line: str, *, model: str = HUMAN_MODEL) -> dict:
    """Ask the reply check's questions about an own reply `line`."""
    return _json_request(
        model,
        REPLY_CHECK_MAX_TOKENS,
        "reply_check",
        {
            "reason": {"type": "string"},
            **{q: {"type": "boolean"} for q in ("asked", *SILENCING, UNSHOWN)},
        },
        REPLY_CHECK_PROMPT,
        {
            "character": context["character"],
            "history": context["history"],
            "current_event": context["current_event"],
            "LINE": line,
        },
    )


def parse_reply_check(response: dict) -> tuple[str, list[str], str]:
    """The verdict — `say`, `not_sure`, `declines` or `silent` — the questions
    that decided it, and the reason given."""
    questions = ("asked", *SILENCING, UNSHOWN)
    parsed = _parse(response, {"reason", *questions}, "reply check")
    if not isinstance(parsed["reason"], str) or any(
        not isinstance(parsed[q], bool) for q in questions
    ):
        raise ValueError(f"reply check must be a reason and booleans: {parsed!r}")
    silencing = [q for q in SILENCING if parsed[q]] + ([] if parsed["asked"] else ["not asked"])
    if silencing == [ACTS]:
        return "declines", silencing, parsed["reason"]
    if silencing:
        return "silent", silencing, parsed["reason"]
    if parsed[UNSHOWN]:
        return "not_sure", [UNSHOWN], parsed["reason"]
    return "say", [], parsed["reason"]


def compose_payload(context: dict, *, model: str = HUMAN_MODEL) -> dict:
    """Ask for the character's own reply, or null."""
    observations = {key: value for key, value in context.items() if key != "candidates"}
    return _json_request(
        model,
        COMPOSE_MAX_TOKENS,
        "character_line",
        {"say": {"type": ["string", "null"]}},
        COMPOSE_PROMPT,
        observations,
    )


# Words that say nothing a reserved line reserves. Taking content words as the
# words over three letters would leave "The red one, please." only "please":
# every reply with a "please" in it would be withheld, and "red" would pass
# unseen.
FUNCTION_WORDS = frozenset(
    re.findall(
        r"[a-z]+",
        """a an the and or but so to of in on at for with from by as if then than
        i me my mine you your yours we us our he him his she her hers they them their
        it its this that these those there here s m d ll re ve t
        is are was were be been being am do does did have has had will would can could
        shall should may might must just please thanks thank yes no not okay ok oh well
        sure one ones""",
    )
)


def repeats_reserved(line: str, reserved: tuple[str, ...], own_lines: tuple[str, ...] = ()) -> bool:
    """Whether an own reply says a reserved line, in its words or near them.

    Told not to, gpt-4.1-mini answered "what does it look like?" with the
    reserved line word for word. The reply is not shown those lines
    (`COMPOSE_PROMPT_V`); this still catches what reaches it another way, from
    the profile or the history. Most of the shorter line's content words in the
    other is a repeat, whatever the order, when they share two of them, or the
    one a single-word reserved line has: one shared word of a longer line is a
    topic, not the line.

    Words the character already said in this scene (`own_lines`) give nothing
    away and are not counted; the robot's words still do, or a reply echoing the
    robot's question would say the line its words were kept for. Arthur asked for
    his red box to go "on the kitchen table" and, asked "is it all right to move
    the red box?",
    answered "Yes, go ahead and take the red box to the kitchen table.": his
    own words matched the reserved "The dining table in the kitchen." and he
    said nothing.
    """

    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z]+", text.lower())) - FUNCTION_WORDS

    known = set().union(*map(words, own_lines))
    said = words(line) - known
    for other in (words(r) - known for r in reserved):
        shared = len(said & other)
        shorter = min(len(said), len(other))
        if shorter and shared >= min(2, len(other)) and shared / shorter >= 0.6:
            return True
    return False


def remembered_payload(context: dict, preferences: list[dict], *, model: str = HUMAN_MODEL) -> dict:
    """Ask which of `preferences`, if any, the robot's current words ask about."""
    return _json_request(
        model,
        REMEMBERED_MAX_TOKENS,
        "remembered_preference",
        {"asked": {"type": ["string", "null"], "enum": [*(p["id"] for p in preferences), None]}},
        REMEMBERED_PROMPT,
        {
            "history": context["history"],
            "current_event": context["current_event"],
            "PREFERENCES": preferences,
        },
    )


def parse_remembered(response: dict, preferences: list[dict]) -> str | None:
    asked = _parse(response, {"asked"}, "remembered preference")["asked"]
    if asked is not None and asked not in {p["id"] for p in preferences}:
        raise ValueError(f"asked about {asked!r}, not one of {[p['id'] for p in preferences]}")
    return asked


def parse_line(response: dict) -> str | None:
    say = _parse(response, {"say"}, "composed line")["say"]
    if say is not None and (not isinstance(say, str) or not say.strip()):
        raise ValueError(f"a composed line must be null or words: {say!r}")
    return say


def _json_request(
    model: str, max_tokens: int, name: str, properties: dict, system: str, user: dict
) -> dict:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(_jsonable(user), ensure_ascii=False)},
        ],
    }


def _parse(response: dict, keys: set[str], what: str) -> dict:
    content = chat.content(response)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as broken:
        raise ValueError(f"{what} answer is not JSON: {content!r}") from broken
    if not isinstance(parsed, dict) or set(parsed) != keys:
        raise ValueError(f"{what} answer must hold exactly {sorted(keys)}: {content!r}")
    return parsed


def people_context(
    *,
    character: str,
    scene_person,
    history: list[dict],
    stimulus: dict,
    rule: Reaction,
    response: LlmSelectResponse | FixedResponse,
    decision_at: datetime,
    profile: dict | None = None,
) -> dict:
    past, current = _observations(character, history, stimulus, rule.id)
    return _jsonable(
        {
            "character": {
                "id": character,
                "place": scene_person.place,
                "at": scene_person.at,
                "occupation": scene_person.occupation,
                "mood": scene_person.mood,
                "profile": profile,
            },
            "history": past,
            "response_state": _response_state(past),
            "current_event": current,
            "decision_at": decision_at,
            **(
                {
                    "candidates": [
                        candidate.model_dump(mode="json") for candidate in response.candidates
                    ]
                }
                if isinstance(response, LlmSelectResponse)
                else {
                    "fixed_actions": [action.model_dump(mode="json") for action in response.actions]
                }
            ),
        }
    )


def _response_state(history: list[dict]) -> dict:
    """What this response set already did: its completed authored choices, the
    character's own replies apart from them, and how often it stayed silent.

    Own replies are counted apart: shown `{"own_reply": 1}` among the authored
    choices, the condition check read it as the authored answer already given
    and refused Theo's release three times in the v7.1 run. Listing every
    authored choice at zero instead broke the selection: asked "may I open it
    and enter?", it chose none 5 times in 5 where the counts without zeros
    chose the permission 5 times in 5. Apart, both held: 5 in 5 and 15 in 15.
    """
    completed = Counter(
        event["candidate_id"]
        for event in history
        if event["kind"] == "response_completed" and event["this_response_set"]
    )
    own = completed.pop("own_reply", 0)
    return {
        "completed_candidate_counts": dict(sorted(completed.items())),
        "own_reply_count": own,
        "silence_count": sum(
            event["kind"] == "no_response" and event["this_response_set"] for event in history
        ),
    }


def _jsonable(value):
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return copy.deepcopy(value)


def _observations(character: str, history: list[dict], stimulus: dict, rule_id: str):
    past, current = [], None
    own_speech = {}
    for row in history:
        kind = row.get("kind") or row["record"]
        event = None
        is_current = False
        if kind == "heard":
            event = {
                "kind": "speech",
                "at": row["at"],
                "speaker": row["speaker"],
                "text": row["text"],
            }
            is_current = (
                stimulus["kind"] == "speech_finished"
                and row["utterance_id"] == stimulus["utterance_id"]
            )
            if is_current and row["speaker"] != stimulus["speaker"]:
                raise ValueError("current event does not match its hearing record")
        elif kind == "utterance_started":
            if row["speaker"] != character:
                raise ValueError("private speech history belongs to another character")
            own_speech[row["utterance_id"]] = row
        elif kind == "utterance_finished":
            if row["utterance_id"] not in own_speech:
                raise ValueError("utterance_finished has no matching utterance_started")
            started = own_speech.pop(row["utterance_id"])
            event = {
                "kind": "speech",
                "at": row["at"],
                "speaker": character,
                "text": started["text"],
            }
        elif kind == "utterance_interrupted":
            if row["utterance_id"] not in own_speech:
                raise ValueError("utterance_interrupted has no matching utterance_started")
            own_speech.pop(row["utterance_id"])
            event = {"kind": "speech_interrupted", "at": row["at"], "speaker": character}
        elif kind == "action_finished":
            action = row.get("action")
            if action is not None and action["kind"] != "say":
                event = {
                    "kind": "action_completed",
                    "at": row["at"],
                    "actor": character,
                    "action": action,
                }
        elif kind == "reaction_completed":
            if row["choice_id"] is not None:
                event = {
                    "kind": "response_completed",
                    "at": row["at"],
                    "candidate_id": row["choice_id"],
                    "this_response_set": row["reaction_id"] == rule_id,
                }
        elif kind == "reaction_decision":
            if row["decision"] == "silence":
                event = {
                    "kind": "no_response",
                    "at": row["at"],
                    "candidate_id": row.get("choice_id"),
                    "this_response_set": row["reaction_id"] == rule_id,
                }
        elif kind == "episode_started":
            event = {"kind": kind, "at": row["at"]}
            is_current = row["id"] == stimulus["id"]
        elif kind in {
            "episode_elapsed",
            "robot_knock_finished",
            "character_received_object",
            "doorbell_rang",
            "speech_started",
            "speech_progress",
            "robot_command_observed",
        }:
            fields = {
                "episode_elapsed": ("seconds",),
                "robot_knock_finished": ("room_id", "door_id"),
                "character_received_object": ("character", "object_id", "thing_kind"),
                "doorbell_rang": (),
                "speech_started": ("speaker",),
                "speech_progress": ("speaker", "text"),
                "robot_command_observed": ("command", "phase"),
            }[kind]
            event = {"kind": kind, "at": row["at"], **{key: row[key] for key in fields}}
            is_current = row["id"] == stimulus["id"]
        elif kind not in {
            "action_started",
            "action_failed",
            "action_interrupted",
            "sequence_cancelled",
        }:
            raise ValueError(f"unsupported character observation record {kind!r}")
        if is_current:
            if current is not None:
                raise ValueError("current event has duplicate observation records")
            current = {**event, "kind": stimulus["kind"]}
        elif event is not None:
            past.append(event)
    if current is None:
        raise ValueError("current event requires a matching private observation or hearing record")
    return past, current


ARBITRATION_PROMPT_V = 6
ARBITRATION_PROMPT = """Choose at most one character and reaction rule for this event.
Return only JSON {"choice": "option-N"} naming one supplied option_id,
or {"choice": null} if nobody should respond. The option_id identifies an
entire character and reaction rule pair, not a nested dialogue candidate.
Do not select dialogue or invent ids. The chosen character's own selector will
choose its authored response. A fixed rule executes its authored actions.

Each entry contains ONLY that character's perceived event and private history.
Do not attribute another character's private facts or observations to them.
Use the actual words, addressee and completed conversation to decide who should
respond. Hearing a sentence does not mean being addressed. An explicit name or
a question about one character's order normally calls for that character alone.
When the question explicitly names a character as the subject or addressee,
prefer that character to confirm or correct their own facts. Do not substitute
another character merely because the mistaken object belongs to that other
character. For an unnamed ownership question, choose the actual owner instead.
For speech progress use only the supplied prefix; for speech onset use no
unspoken words.
No automatic second respondent follows. Acknowledgements need not get an answer.
A direct address such as "Noemie, ..." directs a statement, apology or farewell
to Noemie. A bystander must not answer it merely because they have an unresolved
request. If the addressee needs no reply, choose nobody. Distinguish direct
address from a name mentioned as the subject of a question about ownership.
The current_event was perceived at its recorded time; decision_at may be later.
Consider subsequent history: already resolved or withdrawn requests need no reply.
Candidate descriptions/actions are possibilities, not things already said.
Respect completed response counts and the authored closure policy.
"""


def arbitration_payload(contexts: list[dict], *, model: str = HUMAN_MODEL) -> dict:
    options = [
        dict(option_id=f"option-{index}", **context) for index, context in enumerate(contexts)
    ]
    return {
        "model": model,
        "max_tokens": 256,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "reaction_arbitration",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "choice": {
                            "type": ["string", "null"],
                            "enum": [*(option["option_id"] for option in options), None],
                        },
                    },
                    "required": ["choice"],
                    "additionalProperties": False,
                },
            },
        },
        "messages": [
            {"role": "system", "content": ARBITRATION_PROMPT},
            {"role": "user", "content": json.dumps({"eligible": options}, ensure_ascii=False)},
        ],
    }


def parse_arbitration(response: dict, eligible: list[tuple[str, str]]) -> tuple[str, str] | None:
    content = chat.content(response)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError("arbitration answer must be a JSON object") from error
    if not isinstance(parsed, dict) or set(parsed) != {"choice"}:
        raise ValueError("arbitration answer must contain exactly choice")
    choice = parsed["choice"]
    if choice is None:
        return None
    options = {f"option-{index}": pair for index, pair in enumerate(eligible)}
    if not isinstance(choice, str) or choice not in options:
        raise ValueError(f"arbitration returned an ineligible option: {choice!r}")
    return options[choice]
