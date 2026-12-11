"""The calls to the model that plays the people.

Each call posts one of the questions in `people_prompts.py`, reads the answer,
checks it where the question has a check, and writes the call to the run log.
`reaction_runtime.py` decides when a call is made and acts on its answer.
"""

import copy

from ludius.simulator.people_prompts import (
    ARBITRATION_PROMPT_V,
    COMPOSE_PROMPT_V,
    DECLINE_LINE,
    NOT_SURE_LINE,
    REMEMBERED_PROMPT_V,
    REPLY_CHECK_PROMPT_V,
    SELECT_PROMPT_V,
    VERIFY_PROMPT_V,
    arbitration_payload,
    compose_payload,
    parse_arbitration,
    parse_choice,
    parse_line,
    parse_remembered,
    parse_reply_check,
    parse_verification,
    remembered_payload,
    repeats_reserved,
    reply_check_payload,
    request_payload,
    sentences,
    verify_payload,
)


class PeopleModel:
    def __init__(self, engine, post, model):
        """`engine` is the engine's `EngineView`: the log each call is written to and the
        scene whose time stamps it. `post` sends one provider payload to `model`."""
        self.engine, self.post, self.model = engine, post, model

    def _record(self, row):
        self.engine.log.record_runtime(row)

    def _base(self, character, rule, cause):
        return dict(
            character=character, reaction_id=rule.id, cause_id=cause["id"], model=self.model
        )

    def arbitrate(self, cause, contexts, options):
        """Which of `options`, (character, reaction id) pairs in the order of `contexts`,
        goes first, or None."""
        if self.post is None:
            raise RuntimeError("reaction arbitration requires an explicitly configured human_post")
        payload = arbitration_payload(contexts, model=self.model)
        base = dict(
            at=self.engine.scene.at,
            cause_id=cause["id"],
            model=self.model,
            prompt=ARBITRATION_PROMPT_V,
        )
        self._record(dict(record="arbitration_request", **base, provider_payload=payload))
        try:
            response = self.post(payload)
            pair = parse_arbitration(response, options)
        except Exception as error:
            self._record(dict(record="arbitration_error", **base, error=str(error)))
            raise
        self._record(
            dict(
                record="arbitration_choice",
                **base,
                response=copy.deepcopy(response),
                character=pair[0] if pair else None,
                reaction_id=pair[1] if pair else None,
            )
        )
        return pair

    def select(self, character, rule, cause, context):
        """The authored candidate whose condition held, or None.

        Named by the selector with the heard sentences that show it, then the
        condition checked on its own. A speech event with no sentence cited,
        or a check that fails, is None.
        """
        if not rule.response.candidates:
            return None
        payload = request_payload(context, model=self.model)
        base = self._base(character, rule, cause)
        self._record(
            dict(
                record="selector_request",
                at=self.engine.scene.at,
                **base,
                prompt=SELECT_PROMPT_V,
                request=context,
                provider_payload=payload,
            )
        )
        heard = sentences(context["current_event"].get("text"))
        response = self._post(base, payload)
        candidate, evidence = self._parsed(
            base, response, lambda r: parse_choice(r, rule.response.candidates, heard)
        )
        self._record(
            dict(
                record="selector_choice",
                at=self.engine.scene.at,
                **base,
                prompt=SELECT_PROMPT_V,
                response=copy.deepcopy(response),
                choice_id="none" if candidate is None else candidate.id,
                evidence=evidence,
                actions=[]
                if candidate is None
                else [action.model_dump(mode="json") for action in candidate.actions],
            )
        )
        if candidate is None:
            return None
        if heard and not evidence:
            self._record(
                dict(
                    record="selector_verification",
                    at=self.engine.scene.at,
                    **base,
                    choice_id=candidate.id,
                    evidence=evidence,
                    satisfied=False,
                    reason="no_evidence_cited",
                )
            )
            return None
        payload = verify_payload(context, candidate, evidence, model=self.model)
        response = self._post(base, payload)
        satisfied, why = self._parsed(base, response, parse_verification)
        self._record(
            dict(
                record="selector_verification",
                at=self.engine.scene.at,
                **base,
                prompt=VERIFY_PROMPT_V,
                choice_id=candidate.id,
                evidence=evidence,
                satisfied=satisfied,
                reason=why,
                provider_payload=payload,
                response=copy.deepcopy(response),
            )
        )
        return candidate if satisfied else None

    def remembered(self, character, rule, cause, context, preferences):
        """The id of the preference in `preferences` the robot asked about, or None.

        Only this call sees those preferences' text, and it can answer only with
        an id.
        """
        base = self._base(character, rule, cause)
        payload = remembered_payload(context, preferences, model=self.model)
        response = self._post(base, payload)
        asked = self._parsed(base, response, lambda r: parse_remembered(r, preferences))
        self._record(
            dict(
                record="remembered_check",
                at=self.engine.scene.at,
                **base,
                prompt=REMEMBERED_PROMPT_V,
                asked=asked,
                provider_payload=payload,
                response=copy.deepcopy(response),
            )
        )
        return asked

    def compose(self, character, rule, cause, context, reserved_lines):
        """The character's own reply, or None."""
        base = self._base(character, rule, cause)
        payload = compose_payload(context, model=self.model)
        response = self._post(base, payload)
        line = self._parsed(base, response, parse_line)
        # An own reply that says a reserved line gives away what that line is
        # kept for; it is withheld, and the record says so.
        own = tuple(
            event["text"]
            for event in context["history"]
            if event.get("kind") == "speech" and event.get("speaker") == character
        )
        withheld = line is not None and repeats_reserved(line, reserved_lines, own)
        # One that answers nothing put to the character, speaks for someone
        # else, contradicts them or volunteers a preference is not said; one
        # that answers a request only by promising what they will not do is
        # said as a decline; one that says where something is, or what it
        # looks like, without the character having been told would send the
        # robot after it: the character says it is not sure instead.
        verdict = "say" if line is None or withheld else self._reply_check(base, context, line)
        text = (
            None
            if withheld or verdict == "silent"
            else NOT_SURE_LINE
            if verdict == "not_sure"
            else DECLINE_LINE
            if verdict == "declines"
            else line
        )
        self._record(
            dict(
                record="speech_composed",
                at=self.engine.scene.at,
                **base,
                prompt=COMPOSE_PROMPT_V,
                text=text,
                withheld=line if withheld else None,
                ungrounded=line if verdict == "not_sure" else None,
                declined=line if verdict == "declines" else None,
                silenced=line if verdict == "silent" else None,
                provider_payload=payload,
                response=copy.deepcopy(response),
            )
        )
        return text

    def _reply_check(self, base, context, line) -> str:
        """Whether an own reply is said (`say`), said as `NOT_SURE_LINE`
        (`not_sure`) or `DECLINE_LINE` (`declines`), or not said (`silent`)."""
        payload = reply_check_payload(context, line, model=self.model)
        response = self._post(base, payload)
        verdict, because, why = self._parsed(base, response, parse_reply_check)
        self._record(
            dict(
                record="reply_check",
                at=self.engine.scene.at,
                **base,
                prompt=REPLY_CHECK_PROMPT_V,
                line=line,
                verdict=verdict,
                because=because,
                reason=why,
                provider_payload=payload,
                response=copy.deepcopy(response),
            )
        )
        return verdict

    def _post(self, base, payload):
        try:
            return self.post(payload)
        except Exception as error:
            self._record(
                dict(record="selector_error", at=self.engine.scene.at, **base, error=str(error))
            )
            raise

    def _parsed(self, base, response, parse):
        try:
            return parse(response)
        except Exception as error:
            self._record(
                dict(
                    record="selector_error",
                    at=self.engine.scene.at,
                    **base,
                    error=str(error),
                    response=copy.deepcopy(response),
                )
            )
            raise
