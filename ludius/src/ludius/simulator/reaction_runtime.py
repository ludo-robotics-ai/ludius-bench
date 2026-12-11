"""Episode-local reactions, decisions, and private character observations."""

import copy
from dataclasses import dataclass

from ludius.episodes.reactions import (
    DoorbellRang,
    EpisodeElapsed,
    EpisodeStarted,
    FixedResponse,
    KnockFinished,
    LlmSelectResponse,
    ReceivedObject,
    RobotCommandObserved,
    SayAction,
    SpeechFinished,
    SpeechProgress,
    SpeechStarted,
    action_groups,
)
from ludius.simulator import character_actions
from ludius.simulator.people_model import PeopleModel
from ludius.simulator.people_prompts import HUMAN_MODEL, USUAL_LINE, people_context


@dataclass
class ActionSequence:
    character: str
    rule_id: str
    cause: dict
    actions: tuple
    choice_id: str | None = None
    index: int = 0
    action_id: str | None = None
    action_state: dict | None = None


class ReactionRuntime:
    def __init__(
        self,
        engine,
        models,
        character_profiles,
        remembered_preferences,
        *,
        human_post=None,
        human_model=HUMAN_MODEL,
    ):
        """`engine` is the engine's `EngineView`, the only part of it this runtime reaches."""
        self.engine, self.models = engine, models
        self.character_profiles = character_profiles
        # Kept apart from the profiles, which every model call is shown: only
        # the check for a question about one of these sees their text.
        self.remembered_preferences = remembered_preferences
        self.people = PeopleModel(engine, human_post, human_model)
        self.uses: dict[str, int] = {}
        self.completed: set[str] = set()
        # Keyed by (rule id, action id): action ids are unique only within a rule. Like
        # `completed`, an entry stays once made, so `after_action` follows the parent's first
        # run, as `after` does.
        self.completed_actions: set[tuple[str, str]] = set()
        # The last line each rule says, per action group: a reaction after a rule may follow
        # that line though the rule still has a walk or a look to make (`_follows_line`).
        self.last_lines: dict[str, set[str]] = {
            rule.id: {
                [a for a in group.actions if isinstance(a, SayAction)][-1].id
                for group in action_groups(rule.response)
                if any(isinstance(a, SayAction) for a in group.actions)
            }
            for model in models.values()
            for rule in model.reactions
        }
        self.seen: set[str] = set()
        self.pending: dict[str, tuple[dict, tuple]] = {}
        self.busy: dict[str, ActionSequence] = {}
        # Sequences on a walk: out of `busy`, so their character can answer what they hear
        # while walking (theo-week added-v63-si10-probe-08: Aria's answer, held until she
        # arrived, reached nobody). Only a spoken reply runs meanwhile. A walk that ends
        # during that reply waits in `landed` and goes on when the reply is over.
        self.walking: dict[str, ActionSequence] = {}
        self.landed: dict[str, ActionSequence] = {}
        self.history: dict[str, list[dict]] = {name: [] for name in engine.scene.people}
        # Who has answered with `USUAL_LINE` this episode: they do not again.
        self.gave_usual: set[str] = set()

    def observe(self, character, row):
        self.history[character].append(dict(row))

    def stimulus(self, kind, source_id, **fields):
        row = dict(
            id=self.engine.log.runtime_id("s"),
            kind=kind,
            at=self.engine.scene.at,
            source_id=source_id,
            **fields,
        )
        self.engine.log.record_runtime(dict(record="stimulus", **row))
        return row

    def _record(self, character, record, **fields):
        row = dict(record=record, at=self.engine.scene.at, character=character, **fields)
        self.engine.log.record_runtime(row)
        self.observe(character, row)

    def dispatch(self, cause):
        if cause["id"] in self.seen:
            return
        # Dispatch is at most once. A selector error fails the run; advance()
        # never replays a stimulus already popped from the event queue.
        self.seen.add(cause["id"])
        if cause["kind"] in {"episode_started", "episode_elapsed"}:
            for character in self.models:
                self.observe(character, cause)
        elif cause["kind"] == "robot_knock_finished":
            for character, person in self.engine.scene.people.items():
                if person.place == cause["room_id"]:
                    self.observe(character, cause)
        elif cause["kind"] == "character_received_object":
            self.observe(cause["character"], cause)
        elif cause["kind"] == "doorbell_rang":
            for character, person in self.engine.scene.people.items():
                if person.place is not None:
                    self.observe(character, cause)
        elif cause["kind"] in {"speech_started", "speech_progress"}:
            for character in cause["heard_by"]:
                if character != "robot":
                    self.observe(character, cause)
        elif cause["kind"] == "robot_command_observed":
            for character in cause["witnessed_by"]:
                self.observe(character, cause)
        perceived = tuple(
            (character, rule)
            for character, model in self.models.items()
            for rule in model.reactions
            if self.matches(character, rule.on, cause)
        )
        self._dispatch_perceived(cause, perceived)

    @staticmethod
    def _speaks(rule):
        # A selecting response can always answer in the character's own words.
        return isinstance(rule.response, LlmSelectResponse) or any(
            isinstance(action, SayAction)
            for group in action_groups(rule.response)
            for action in group.actions
        )

    @staticmethod
    def _says_only(rule):
        # A selecting response with no candidate can answer only in words.
        return all(
            isinstance(action, SayAction)
            for group in action_groups(rule.response)
            for action in group.actions
        )

    def _speech_reserved(self, character):
        """Whether someone else's line is under way or still to come; a walker's own later
        lines do not hold back their reply."""
        return any(actor != "robot" for actor in self.engine.speech.active) or any(
            isinstance(action, SayAction)
            for sequence in (
                *self.busy.values(),
                *(s for s in self.walking.values() if s.character != character),
            )
            for action in sequence.actions[sequence.index :]
        )

    def _follows_line(self, rule_id, cause) -> bool:
        """Whether `cause` is the finish of the last line `rule_id` says. Gated on that rule's
        completion alone, a reply its words call for was locked out whenever the rule walks off
        after speaking: the line's end came and went with the walk still running (multi-party
        week w1, five scenes whose openings never ran)."""
        utterance = self.engine.speech.utterances.get(cause.get("utterance_id"))
        if cause["kind"] != "speech_finished" or utterance is None:
            return False
        return utterance.source_action_id in self.last_lines.get(rule_id, ())

    def _dispatch_perceived(self, cause, perceived):
        if (
            cause["kind"] == "speech_progress"
            and self.engine.speech.utterances[cause["utterance_id"]].status != "speaking"
        ):
            for character, rule in perceived:
                self._decision(character, rule, cause, "source_speech_ended")
            return
        eligible = []
        for character, rule in perceived:
            reason = None
            if (
                rule.after
                and rule.after not in self.completed
                and not self._follows_line(rule.after, cause)
            ):
                reason = "dependency_locked"
            elif (
                isinstance(rule.response, FixedResponse)
                and self.uses.get(rule.id, 0) >= rule.response.max_uses
            ):
                reason = "use_exhausted"
            elif not all(c.holds(self.engine.scene, self.engine.opening) for c in rule.conditions):
                reason = "condition_false"
            if reason is None:
                eligible.append((character, rule))
            else:
                self._decision(character, rule, cause, reason)
        # Busy actors delay execution; they do not resolve competing authored replies.
        # Reject the ambiguous event before scheduling, even if one reply would wait.
        inside_speech = [
            (character, rule)
            for character, rule in eligible
            if self.engine.scene.people[character].place is not None
            and isinstance(rule.response, FixedResponse)
            and self._speaks(rule)
        ]
        if len(inside_speech) > 1:
            for character, rule in inside_speech:
                self._decision(character, rule, cause, "scenario_speech_conflict")
            raise ValueError(
                f"Multiple fixed speech reactions for {cause['id']}: "
                + ", ".join(rule.id for _, rule in inside_speech)
            )
        if inside_speech:
            retained = []
            for character, rule in eligible:
                if (
                    self.engine.scene.people[character].place is None
                    or (character, rule) == inside_speech[0]
                    or not self._speaks(rule)
                ):
                    retained.append((character, rule))
                else:
                    self._decision(character, rule, cause, "scenario_speech_priority")
            eligible = retained
        blocked = False
        for character, rule in eligible:
            if (
                (
                    rule.after_action is not None
                    and (rule.after, rule.after_action) not in self.completed_actions
                )
                or character in self.busy
                or character in self.landed
                or (character in self.walking and not self._says_only(rule))
                or character in self.engine.speech.active
                or (
                    self._speaks(rule)
                    and self._speech_reserved(character)
                    and not (
                        isinstance(rule.response, FixedResponse) and rule.response.allow_overlap
                    )
                )
            ):
                blocked = True
                self._decision(character, rule, cause, "deferred")
        if blocked:
            self.pending[cause["id"]] = (cause, perceived)
            return
        if not eligible:
            return
        # Someone out of the house is not in the conversation: their reaction
        # cannot compete with anyone inside, so it runs without arbitration.
        inside = [pair for pair in eligible if self.engine.scene.people[pair[0]].place is not None]
        chosen = (
            None
            if not inside
            else inside[0]
            if len(inside) == 1
            else self._arbitrate(cause, inside)
        )
        for character, rule in inside:
            if chosen is None or (character, rule) != chosen:
                self._decision(
                    character, rule, cause, "silence" if chosen is None else "not_selected"
                )
        for pair in eligible:
            if pair not in inside or pair == chosen:
                self._start(*pair, cause)

    def _start(self, character, rule, cause):
        actions, choice_id = self._actions_for(character, rule, cause)
        self._decision(character, rule, cause, "selected" if actions else "silence", choice_id)
        if actions:
            sequence = ActionSequence(character, rule.id, cause, actions, choice_id)
            self.busy[character] = sequence
            self.engine.enqueue("action_start", (sequence, sequence.index))

    def _decision(self, character, rule, cause, decision, choice_id=None):
        self._record(
            character,
            "reaction_decision",
            reaction_id=rule.id,
            cause_id=cause["id"],
            source_id=cause["source_id"],
            decision=decision,
            choice_id=choice_id,
            uses=self.uses.get(rule.id, 0),
        )

    def drain(self):
        # Each saved event is retried once per scheduler checkpoint. A selection,
        # including silence, consumes it permanently; blocked events remain FIFO.
        pending, self.pending = self.pending, {}
        for cause, perceived in pending.values():
            kept = []
            for character, rule in perceived:
                if self._own_reply(rule) and self._spoke_since(character, cause):
                    self._decision(character, rule, cause, "superseded")
                else:
                    kept.append((character, rule))
            if kept:
                self._dispatch_perceived(cause, tuple(kept))

    @staticmethod
    def _own_reply(rule) -> bool:
        """A rule that only ever answers in the character's own words: no authored candidate."""
        return isinstance(rule.response, LlmSelectResponse) and not rule.response.candidates

    def _spoke_since(self, character, cause) -> bool:
        """Whether `character` began a line after `cause`. An own reply held that long answers a
        moment its own words already moved past: Grace's reply to the robot waited while she
        welcomed Chloe, then came out as "No, thanks." just after Chloe asked her something else
        (multi-party week w2, wed-1140-scene-01)."""
        return any(
            u.speaker == character and u.started_at > cause["at"]
            for u in self.engine.speech.utterances.values()
        )

    def _context(self, character, rule, cause):
        return people_context(
            character=character,
            scene_person=self.engine.scene.people[character],
            history=copy.deepcopy(self.history[character]),
            stimulus=cause,
            rule=rule,
            response=rule.response,
            profile=self.character_profiles.get(character),
            decision_at=self.engine.scene.at,
        )

    def _arbitrate(self, cause, eligible):
        contexts = [
            dict(reaction_id=rule.id, **self._context(character, rule, cause))
            for character, rule in eligible
        ]
        pair = self.people.arbitrate(
            cause, contexts, [(character, rule.id) for character, rule in eligible]
        )
        return next(
            ((character, rule) for character, rule in eligible if (character, rule.id) == pair),
            None,
        )

    def _actions_for(self, character, rule, cause):
        """The actions to run for this event, and the choice that produced them.

        A fixed response runs as written. A selecting one runs the authored
        candidate whose condition held, its lines as written, or else the
        character's own reply, or nothing: `own_reply` and `none` are the
        runtime's choices beside the authored ids.
        """
        if isinstance(rule.response, FixedResponse):
            return rule.response.actions, None
        if self.people.post is None:
            raise RuntimeError("llm_select requires an explicitly configured human_post")
        context = self._context(character, rule, cause)
        candidate = self.people.select(character, rule, cause, context)
        if candidate is not None:
            return candidate.actions, candidate.id
        # Only a finished sentence of the robot's is answered: a prefix is not a
        # question yet, and the others' talk is scripted between themselves.
        if cause["kind"] == "speech_finished" and cause.get("speaker") == "robot":
            reserved = tuple(
                action.text
                for c in rule.response.candidates
                for action in c.actions
                if isinstance(action, SayAction)
            )
            line = (
                USUAL_LINE
                if self._asks_remembered(character, rule, cause, context)
                else self.people.compose(character, rule, cause, context, reserved)
            )
            if line is not None:
                mood = self.engine.scene.people[character].mood
                say = SayAction(id=f"{rule.id}-reply", kind="say", text=line, emotion=mood)
                return (say,), "own_reply"
        return (), "none"

    def _asks_remembered(self, character, rule, cause, context) -> bool:
        """Whether the robot asked about a preference it is tested on remembering.

        A character with none listed, or who already gave their usual this
        episode, is not asked about.
        """
        preferences = self.remembered_preferences.get(character, [])
        if not preferences or character in self.gave_usual:
            return False
        if self.people.remembered(character, rule, cause, context, preferences) is None:
            return False
        self.gave_usual.add(character)
        return True

    def matches(self, character, on, cause):
        if on.kind != cause["kind"]:
            return False
        if isinstance(on, EpisodeStarted):
            return True
        if isinstance(on, EpisodeElapsed):
            return on.seconds == cause["seconds"]
        if isinstance(on, KnockFinished):
            return (
                on.room_id == cause["room_id"]
                and self.engine.scene.people[character].place == on.room_id
            )
        if isinstance(on, SpeechFinished | SpeechStarted | SpeechProgress):
            return on.speaker == cause["speaker"] and on.heard_by in cause["heard_by"]
        if isinstance(on, ReceivedObject):
            return on.character == cause["character"] and on.thing_kind == cause["thing_kind"]
        if isinstance(on, DoorbellRang):
            return self.engine.scene.people[character].place is not None
        if isinstance(on, RobotCommandObserved):
            return (
                on.command == cause["command"]
                and on.phase == cause["phase"]
                and character in cause["witnessed_by"]
            )
        raise TypeError(f"unsupported trigger {on}")

    def start_action(self, sequence, index, stimuli):
        if (
            self.busy.get(sequence.character) is not sequence
            or sequence.index != index
            or sequence.action_id is not None
        ):
            return None
        sequence.action_id = self.engine.log.runtime_id("a")
        if sequence.index == 0:
            self.uses[sequence.rule_id] = self.uses.get(sequence.rule_id, 0) + 1
        self._record(
            sequence.character,
            "action_started",
            action_id=sequence.action_id,
            reaction_id=sequence.rule_id,
            cause_id=sequence.cause["id"],
            source_id=sequence.cause["source_id"],
            source_action_id=getattr(sequence.actions[sequence.index], "id", None),
            uses=self.uses[sequence.rule_id],
            action=sequence.actions[sequence.index].model_dump(mode="json"),
        )
        try:
            return character_actions.start(sequence, self.engine, stimuli)
        except Exception as error:
            self.fail_action(sequence, error)
            raise

    def fail_action(self, sequence, error):
        self._record(
            sequence.character,
            "action_failed",
            action_id=sequence.action_id,
            reaction_id=sequence.rule_id,
            cause_id=sequence.cause["id"],
            source_action_id=getattr(sequence.actions[sequence.index], "id", None),
            error=str(error),
        )
        self._release(sequence)

    def _release(self, sequence):
        """Take `sequence` off its character; a walk that landed meanwhile goes on."""
        character = sequence.character
        if self.walking.get(character) is sequence:
            del self.walking[character]
            return
        del self.busy[character]
        waiting = self.landed.pop(character, None)
        if waiting is not None:
            self.busy[character] = waiting
            self.finish_action(waiting)

    def start_walk(self, sequence):
        self.walking[sequence.character] = self.busy.pop(sequence.character)

    def end_walk(self, sequence):
        """The walk is over: the sequence goes on, or waits for a reply still running."""
        del self.walking[sequence.character]
        if sequence.character in self.busy:
            self.landed[sequence.character] = sequence
            return
        self.busy[sequence.character] = sequence
        self.finish_action(sequence)

    def cancel_all(self):
        parked = (*self.walking.values(), *self.landed.values())
        self.walking.clear()
        self.landed.clear()
        for sequence in tuple(self.busy.values()):
            self.cancel_sequence(sequence)
        for sequence in parked:
            self.busy[sequence.character] = sequence
            self.cancel_sequence(sequence)

    def finish_action(self, sequence, *, interrupted=False):
        if self.busy.get(sequence.character) is not sequence or sequence.action_id is None:
            return
        action = sequence.actions[sequence.index]
        self._record(
            sequence.character,
            "action_interrupted" if interrupted else "action_finished",
            action_id=sequence.action_id,
            reaction_id=sequence.rule_id,
            cause_id=sequence.cause["id"],
            source_action_id=getattr(action, "id", None),
            action=action.model_dump(mode="json"),
        )
        sequence.action_id = None
        sequence.action_state = None
        if interrupted:
            self._release(sequence)
            return
        if action.id is not None:
            self.completed_actions.add((sequence.rule_id, action.id))
        sequence.index += 1
        if sequence.index == len(sequence.actions):
            self.completed.add(sequence.rule_id)
            self._record(
                sequence.character,
                "reaction_completed",
                reaction_id=sequence.rule_id,
                cause_id=sequence.cause["id"],
                choice_id=sequence.choice_id,
            )
            self._release(sequence)
        else:
            self.engine.enqueue("action_start", (sequence, sequence.index))

    def cancel_sequence(self, sequence):
        """Cancel the remainder without rewriting any completed action outcome."""
        if sequence.action_id is not None:
            self.finish_action(sequence, interrupted=True)
        else:
            self._release(sequence)
        self._record(
            sequence.character,
            "sequence_cancelled",
            reaction_id=sequence.rule_id,
            cause_id=sequence.cause["id"],
            next_action_index=sequence.index,
        )
