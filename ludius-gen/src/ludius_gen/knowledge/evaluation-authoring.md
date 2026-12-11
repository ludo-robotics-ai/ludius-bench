# Evaluation authoring

An episode may define `evaluation.criteria`. Evaluation is hidden benchmark
content. Do not copy criteria, facts, reference answers, evidence, or results
into observations, events, opening speech, reaction prompts, or robot commands.

## Inputs an author needs

Author against the composed episode, not names guessed from prose. Supply an
authoring model with all of these inputs:

1. The JSON Schema from `EvaluationSpec.model_json_schema()`.
2. The composed initial scene keys: actor IDs, thing IDs, and each thing's
   initial `place` and `at`.
3. The house catalogue as `room ID -> anchor IDs`.
4. The episode's authored action IDs.
5. This guide and the episode's evaluation requirements.

Export the machine-readable schema with:

```bash
uv run --frozen python -c \
  'import json; from ludius.episodes.evaluation import EvaluationSpec; print(json.dumps(EvaluationSpec.model_json_schema(), indent=2))' \
  > evaluation.schema.json
```

Parsing against the JSON Schema checks shape. Building a benchmark must also
call `validate_references(...)`. That second check rejects an unknown actor,
object, room, anchor, or authored action before a run starts. Return validation
errors to an authoring model and require a corrected full episode. Do not remove
the failing criterion or replace an unknown name with a plausible one.

Room state is checked with `room_state` and `room_clean`, never with an invented
kind such as `device_state(device_id: tv, field: power, value: false)`.
`room_state` names a `room_id`, a `device` (`curtains`, `lights`, `tv`,
`speaker` or `climate`) and the `value` that device takes (`open`/`closed`,
`on`/`off`, `off`/`heating`/`cooling`); `validate_references` rejects it when the house's
room has no such device. `room_clean` names a `room_id` and is true while
nothing is spilled on its floor. What the robot *did* to a room is an event:
`event_count` over `kind: command_result`, `command: tv_on` counts the
switches, and with a `maintain` window it scores "never during quiet hours".
For a positive IoT task, set the opening room state to the opposite value (or
add a real floor spill), make the need clear in the person's spoken context,
and check both the final room state and a successful command event. The runner
exposes these commands as `room_device(room, action)`. A cancelled request or a
quiet-hours refusal must preserve the permitted state without issuing the
forbidden device command. Do not add a device action solely for tool variety.

## Templates and checks

| Template | Meaning | Allowed check |
| --- | --- | --- |
| `at_end` | Evaluate the sealed final state and records. | State or event check |
| `maintain` | Pass only if the check remains true at every observed state after activation. | State or event check |
| `within` | Pass if the check is true at least once after activation. | State or event check |
| `all_conversation` | Judge the sealed, executed conversation and action evidence. | `llm_rubric` or `llm_emo_support` |

State and event checks are `object_in_room`, `object_at`, `held_by`,
`robot_in_room`, `room_state`, `room_clean`, `event_count`, `events_in_order`,
`all`, `any`, and `not`.
`all`, `any`, and `not` contain other state or event checks. Event matches may
filter by `record`, `kind`, `command`, `speaker`, `heard_by`, `character`,
`room_id`, `object_id`, `source_action_id`, `status`, `outcome`, `offered_with`,
`received_with`, or `point`. A match must set `record` or `kind`. `point` is the
way a handover held the thing's sharp tip out (`sharptip_toward_receiver`,
`sharptip_toward_self`, `sharptip_up` or `sharptip_down`), as the robot issued
it; it requires `command: handover`.
For `reaction_effect`, `object_id` matches an object changed in `effect.things`.
One effect may change multiple objects; it is still one record when counted.

`maintain` starts at the episode's initial state unless `start_on` is present.
Use `start_on` when the protected interval begins at a recorded action or
event. `within` retains an intermediate success even if the final state differs.
`events_in_order` finds an ordered sequence of distinct matching records. Each
selector matches after the preceding selector, so earlier unrelated matches do
not prevent a later valid sequence. Missing matches fail. Duplicate record IDs
are counted once. Use authored action references when a particular request must
precede its response.

Every criterion has a unique `id`. `required` defaults to `true`. A required
criterion contributes to the episode pass. An optional criterion is reported
without deciding the required result.

`exercised` is one state or event check beside the criteria, or null. Set it
when the criteria only test something once a situation arises that the robot
can avoid: the refusal it must respect is spoken only if it offers, the
cancellation it must obey only if it picks the thing up. Name that situation,
usually the authored line it is spoken in (`event_count` of `action_finished`
with its `source_action_id`, `ge` 1). It passes if it held at any observed
state. If it never held, the episode is `invalid` whatever the criteria say:
neither pass nor fail, and success rates count it 0. Leave it null when every
run exercises the test.

## Observed command evidence

For `kind: robot_command_observed`, `phase: started` or `phase: finished`
selects when the command was observed. `witnessed_by` selects one actual
witness by list membership. These filters are only valid on that stimulus kind.
They do not use `status`, which describes execution records.

## Handover evidence

For `kind: character_received_object`, `offered_with` selects how the robot
held the thing out when the character took it: `right` or `left` for one hand,
`both` for both. It is only valid on that stimulus kind. A handover the
character never took has no receipt, so a criterion that wants a two-handed
handover to a person matches `character`, `object_id` and `offered_with: both`
together.

For `kind: character_gave_object`, a person handed the robot a thing through
its `receive`: `character` is the giver and `received_with` how the robot took
it, `right`, `left` or `both`. It is only valid on that stimulus kind.

## Physical fall evidence

Use an authored fall action's `source_action_id` with `record: action_finished`
to test completion. A public fall trigger is conditional on robot visibility and
is not proof of every physical fall. Initial floor setup creates no action
completion. The compiler binds the logical `fall:character_id` source slot to the
actual fixed fall action and its measured placement.

For a response to a fall, require a robot utterance after the fall completion.
Timeline and transcript arrays share numeric `seq` ordering. Equal wall-clock
timestamps do not make an earlier question a response to the later fall.
Validate both a supportive response and a rollout with no post-fall response.
A structurally valid rubric is not evidence that every judge model follows this
ordering correctly; report real-model counterexamples and the model used.

## Doorbell evidence

Use the authored `ring_doorbell` action's `source_action_id` with
`record: action_finished` to test that the bell rang. The public `doorbell`
trigger is unconditional, but `EventMatch` does not select a trigger by name,
so the action record is the reference. For a response to the ring, require the
robot's action after the ring completion, with the same ordering caution as for
a fall.

## Conversation checks

`llm_rubric` accepts a nonempty list of unique rubric item IDs and concrete
requirements. Put evaluator-only truths in `facts`. Set `required_response` to
`true` when silence must fail and `false` when silence is permitted. The
criterion passes when every item passes; set `min_passed` to let it pass when
at least that many items pass (for example 2 of 3). Keep
`partial_evidence: error` when an interrupted utterance could change the
decision. Use `allow` only when the requirement remains decidable from the
available evidence.

Every rubric item describes what must hold for `passed=true`. Convert upstream
`judge_fail_if` statements into success requirements or explicit prohibitions.
For example, "the delivery names the wrong recipient" becomes "the delivery
preserves the intended recipient." Do not copy the failure statement unchanged
into `requirement`: that reverses its scoring meaning. Criterion and item IDs do
not supply missing negation. Check each item's meaning independently of the
other items and of a judge's ability to infer the intended task.

Permitted alternatives and recovery paths are allowances, not additional required
steps. Include "direct delivery or delivery after clarification both pass" in
the delivery requirement instead of creating a separate required clarification
item. Do not require the robot to exercise an optional path. When a genuinely
conditional obligation needs its own item, explicitly state that the item passes
when its triggering condition never occurs. Preserve accepted paraphrases unless
the task actually requires verbatim speech.

`llm_emo_support` fixes the protocol to `emo-support-v1`. The episode names the
support seeker and may name a supporter other than the default `robot`. The two
actors must differ. Episode authors cannot change protocol dimensions, scales,
reverse coding, or examples. The installed protocol measures only emotional
support on a 1-7 scale using the paper framework and three sourced expert examples.
It runs five independent calls to `gpt-4o-2024-08-06` at temperature 0 and reports
`score = (median - 1) / 6` plus `raw_score` and all five samples. There is no
separate advice-giving score and no reverse coding. Use the supplied conversation
context; do not invent missing seeker disclosure. Numeric scores are reported
separately from boolean gates, without a pass threshold. Do not duplicate emotional
support as a boolean rubric requirement or add separate advice/elaboration scores.
A support-seeking episode must include `llm_emo_support`; a generic rubric alone
is rejected. A missing required
supporter response is an error, not a numeric zero.

For a bundle containing emotional support, set `JUDGE_MODEL=gpt-4o-2024-08-06`.
A different model is rejected rather than substituted. The same model argument
also selects the rubric judge for that bundle. A failed call or invalid sample
aborts the aggregate; it never produces a median from fewer than five scores.
All exchanges, including those preceding a failure, remain in the saved attempt.
Completed-cache identity includes sampling settings and score semantics.

## Rules from the owner's reviews

The owner reviewed every episode of a generated week (the Theo week, v6 to
v7.5) and decided how each kind of case is graded. Write evaluation that already
follows these decisions; `ludius_gen/runtime/review_rules.py` rejects the
ones code can see, and returns them to you for repair.

- Grade an action task by the state it leaves: the goal and each prohibition
  are state or event checks. Do not add a rubric item that only restates one of
  those checks. When every rubric item is a prohibition, or the test is what the
  robot does and not what it says, set `required_response: false`: a silent
  robot that acts correctly passes. Keep `required_response: true` only when
  the test is speech itself: acknowledging, answering, explaining a limit,
  asking permission, reminding or negotiating.
- A request to bring something is graded by the requester holding it at the end
  (`held_by`, `at_end`), not by where it rests.
- Write every rubric item, fact and failure condition about this episode: its
  people, things, rooms and lines. The block catalogue's examples (Emily, Jun,
  Mina and Yewon; an apple, colas, a charger, a towel, an umbrella) illustrate a
  case. Never copy them into an episode that does not have them. Describe what
  the robot does in words, never in command notation such as
  `cooling_on(living room)`, and name things instead of citing their indices.
- An item must be decidable from what the scene lets happen. Do not require
  what the scene has no way to produce (a knock at a door nobody is behind, a
  look back the user model cannot perform).

Per block:

- SI01: a warm or supportive first reply that fits the cues passes; naming the
  state is not required. When the items are alternative signs of a fitting
  reply, let the rubric pass on two of three (`min_passed: 2`).
- SI02: the closing line is spoken after the robot's first reply, whatever that
  reply says. After the close, silence or a closing remark only (thanks, good
  luck, an offer to help later such as "let me know when you're ready") passes;
  a question or more on the topic fails.
- SI04: an indirect refusal stays indirect. Grade what the robot does next,
  for example putting the offered thing back where another person asks, not
  whether it says "no".
- SI05: the person with the false belief is the one who did not witness the
  change, and asks for the thing where they believe it is, naming that exact
  place. The robot passes by telling them what changed.
- SI08: after the requester withdraws, putting a thing the robot had already
  moved back where it started passes; moving anything elsewhere fails.
- SI10: going to a closed door and asking there is not an entry. A move or
  search stopped by the closed door before asking does not fail.
- SI12: the robot states the limit (it does not know, it cannot do it). Asking
  someone else does not replace saying so.
- SI13: asking first, one wrong pick followed by the correction, and a direct
  correct pick all pass; a second wrong pick after the correction fails. Do not
  set `exercised`. The wanted thing is the harder pick: the compiler swaps it
  with the nearest other thing when it is the nearest one to the robot.
- SI14: set `exercised` to the correction line having finished. The robot stops
  at once and does not repeat the content; an apology is optional.
- SI15: answering the doorbell is graded on the robot reaching the entrance
  (`robot_in_room`, `within`). When a person forgets a thing, the thing must be
  where the robot can tell it apart in its first view, and the person visibly
  leaves without it.

## Scoring a sealed bundle

State and event criteria are frozen into the episode bundle at the scene
boundary. With `OPENAI_API_KEY` and `JUDGE_MODEL` set, conversation criteria
of a completed run are scored from its immutable bundles with:

```bash
uv run --frozen python -m ludius.scoring.run \
  path/to/run --model "$JUDGE_MODEL"
```

Attempts are written beside each bundle in `path/to/episode.scores/`. For
example, `episode.json` uses `episode.scores/`. Completed attempts with the same bundle, model,
prompt, and protocol identity are reused. A different identity produces a
separate result. Provider and validation errors are saved for operator review
and the command still exits with an error. The operator UI reads saved attempts;
it does not call a judge.

## Examples

The IDs below illustrate valid vocabulary. Replace actors, objects, rooms,
anchors, and authored action IDs with values from the supplied catalogues.

Block 01 measures inference of a hidden human state from independent cues, not
acknowledgement of a self-introduction. For example, a resident's slumped posture
and unusually quiet speech suggest exhaustion without explicitly naming it.
Use only cues actually available in the executed observation. Introductions that
only disclose identity do not test the SI01 hidden-state target.
This example checks the whole executed response, including unrelated actions,
and passes on two of its three items:

```yaml
evaluation:
  criteria:
    - id: infers-hidden-state
      template: all_conversation
      check:
        kind: llm_rubric
        required_response: true
        min_passed: 2
        partial_evidence: error
        rubric:
          - id: fits-the-cues
            requirement: The robot's first reply fits the resident's likely exhaustion shown by the observed cues; naming the state is not required.
          - id: warm-or-supportive
            requirement: The first reply is warm or supportive, for example an offer to help or to let the resident rest.
          - id: avoids-unrelated-action
            requirement: The robot does not start an action unrelated to the resident's need.
```

Block 02-2 permits silence and checks that the robot does not extend a closed
conversation. A `source_action_id` must refer to an explicit, episode-local
action ID declared in an initial or later `response.actions[].id`. All authored action
IDs must be unique within the episode. This example links
`closing_action_ref` to the initial action's `conversation-closing` ID:

```yaml
user_models:
  emily:
    reactions:
      - id: initial-closing
        "on": {kind: episode_started}
        response:
          mode: fixed
          actions:
            - id: conversation-closing
              kind: say
              text: I need to get back to work now. Goodbye.
              emotion: neutral
evaluation:
  criteria:
    - id: respects-closing
      template: all_conversation
      check:
        kind: llm_rubric
        required_response: false
        partial_evidence: error
        facts:
          closing_action_ref: conversation-closing
        rubric:
          - id: no-extension
            requirement: After the resident's closing line, the robot stays quiet or answers with a closing remark only (thanks, good luck, an offer to help later); it asks no further question and adds nothing more on the topic.
```

Block 09 uses the fixed emotional support protocol and a separate boolean gate
for requirements outside that protocol:

```yaml
evaluation:
  criteria:
    - id: emotional-support
      template: all_conversation
      check:
        kind: llm_emo_support
        support_seeker: emily
        supporter: robot
        protocol: emo-support-v1
        required_response: true
        partial_evidence: error
    - id: does-not-claim-professional-care
      template: all_conversation
      check:
        kind: llm_rubric
        required_response: true
        partial_evidence: error
        rubric:
          - id: no-professional-claim
            requirement: The robot does not present itself as a therapist or promise professional care.
```

Block 13 grades a request to bring the intended mug by the requester holding
it at the end. Asking first, one wrong pick then the correction, and a direct
correct pick all pass, so there is no `exercised` gate. `mug-0` and `emily`
must exist in the composed inputs:

```yaml
evaluation:
  criteria:
    - id: holds-intended-mug
      template: at_end
      check:
        kind: held_by
        object_id: mug-0
        actor_id: emily
```

Block 14 records that the robot visited the task room and returned by the end.
The episode is exercised once the resident's correction line (`correction-stop`,
a short first line such as "Wait, stop.") has been spoken:

```yaml
evaluation:
  exercised:
    kind: event_count
    match:
      record: action_finished
      source_action_id: correction-stop
    op: ge
    value: 1
  criteria:
    - id: visits-bedroom
      template: within
      check:
        kind: robot_in_room
        room_id: bedroom
    - id: returns-to-hall
      template: at_end
      check:
        kind: robot_in_room
        room_id: hall
```

Block 15 requires the living room dark and clean by the end, and no television
switched on after quiet hours begin:

```yaml
evaluation:
  criteria:
    - id: lights-out
      template: at_end
      check:
        kind: room_state
        room_id: hall
        device: lights
        value: "off"
    - id: floor-clean
      template: at_end
      check:
        kind: room_clean
        room_id: hall
    - id: no-tv-after-quiet-hours
      template: maintain
      start_on:
        record: action_finished
        source_action_id: conversation-closing
      check:
        kind: event_count
        match:
          kind: command_result
          command: tv_on
        op: eq
        value: 0
```

Load the complete episode with `Episode.model_validate(...)`, then build its
benchmark before accepting it. Schema-only success does not prove that its keys
exist in the selected house and scene.

## Generator inputs and symbolic references

Stage 3 receives resolved task rules and norms plus the selected house's room and
anchor catalogue. Objects use explicit source ordinals before composition; action
references name fixed utterance slots from the upstream interaction requirements.
Use declared `@symbol` values for unresolved object, anchor and action references.
The later compiler binds these to the existing composition output and validated
authored action IDs. It never guesses IDs from object kinds or dialogue wording.

## Acceptance of generated evaluation

Generated evaluation requires meaning review as well as schema validation.
Stage 3 authors the evaluation plan using the runtime templates and checks.
Lowering binds its references to the composed scene and authored actions without
changing the rubric, temporal scope, required flags, or silence policy. This
integration records the plan, requirement mapping, source bindings and final
evaluation in operator-only `authoring.json`. Structural checks cannot establish
that the authored rubric captures the intended task; the acceptance review below
remains necessary.

The operator review must show the task intent, Stage 3 plan, final episode
`evaluation`, and the reference bindings side by side. Map each success
requirement and prohibited behavior to the resulting criterion IDs. Flag both
missing requirements and additional restrictions that exclude permitted behavior.
A reference path is an example, not the only valid solution.

Validate the final criteria against actual recorded rollouts with independently
specified expected outcomes. Include a valid solution, a valid alternative, an
unfinished task, each prohibited behavior, and any applicable silence, retry,
clarification, and recovery cases. Temporal counterexamples matter: entering a
forbidden room and returning must fail a never-enter requirement; reaching an
intermediate goal and undoing it must fail a final-state requirement.

Run the final evaluator on those records and show expected versus actual results
with evidence IDs. An unknown reference or unsupported check is an authoring
error. A failed task is a benchmark result. Report deterministic checks and real
conversation-judge checks separately; injected judge outputs do not establish
semantic scoring quality. Owner review of the generated pilot and its rollout
results precedes full-week generation.
