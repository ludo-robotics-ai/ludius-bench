# Episode user-model authoring guide

Read this before authoring or changing episode `user_models`, their generator
prompts, or their validation. This is the maintained authoring policy. Dated HTML
notes record the discussions that led to it.

These requirements do not imply that every event or state below is implemented.
Read the current episode schema and event/action implementations. Report missing
capabilities explicitly; never invent an executable event or substitute a
completed-speech event for an interruption.

## Author one character's event-to-response mapping

For each character, establish what they want, what they know, their willingness
to engage, and their speaking style. Register supported event functions and
arguments, then connect each event to its response candidates and execution
conditions. The event function's contract includes the relevant perception and
timing checks. A world change that the character cannot perceive must not reveal
that change to the character.

For each response, specify:

- The observable trigger and applicable state, including prerequisite reactions,
  use limits, and whether the character is already speaking.
- The intended response, its fixed text/actions, and the facts it may reveal.
- What follows: wait for clarification, resume the request, withdraw the request,
  or end the conversation. If the schema cannot express this, report the gap.
- One positive example and one counterexample to distinguish nearby candidates.

Use real simulator keys where the registered action requires them. Include only
supported actions and valid arguments. Execution still checks physical conditions
such as reach, door state, and hand occupancy.

Choose the narrowest supported event function that proves what the character
perceived:

| Event function | Use it when |
| --- | --- |
| `episode_elapsed` | Internal clock event once at a positive `seconds` offset from setup. Use for the owner finishing their own timed activity even when the robot stays silent. It supplies no external perception or device state. Prerequisites and busy-owner deferral still apply; events at or after the episode boundary do not start a reaction. |
| `episode_started` | Internal event emitted once after setup. Use it for initial actions; it is not a heard event or public trigger. |
| `robot_knock_finished` | The robot completed a physical knock on the named room's door. |
| `speech_finished` | The named speaker completed an utterance and the owning character is in `heard_by`. |
| `speech_started` | The owning character hears the named speaker begin; no words are disclosed. |
| `speech_progress` | An uninterrupted listener receives the words committed so far while the named speaker is still talking. Use it to stop a recap or an answer mid-sentence. |
| `character_received_object` | The owning character actually received an object of the named kind. |
| `robot_command_observed` | A character sees a command start or successful completion within 3 m. Failed or cancelled commands do not emit a finished observation. |
| `doorbell_rang` | The doorbell rang while the owning character was inside the house. It does not say who rang. |

Do not use `speech_finished` for interrupted or unheard speech. Those cases do
not dispatch that event. To respond while the robot is still talking, use
`speech_progress`: its text is the committed prefix, never the planned full
sentence. Partial hearing after an interruption has no event function; report
it rather than treating the planned sentence as perceived. Use `holding` with an explicit `actor` and
`thing_kind` to require a completed pickup that remains in that actor’s hand.
The condition does not replace a perceived trigger or fire on a failed pickup. Use `conditions: [{kind: moved, ...}]` only
as an additional state condition on a supported event. A condition is not an
event and does not dispatch a response by itself.

## Event selection and initial reactions

Author initial instructions under `user_models` with `on: {kind: episode_started}`.
There is no separate `opens` field. Initial and later actions share execution,
authored action IDs, hearing and completion records. A silent episode may have no
initial reaction. An initial rule cannot depend on an `after` rule or a later
state change: the start event does not repeat.

For each perceived event, the runtime checks prerequisites and conditions, then
selects at most one eligible `(character, reaction_id)` pair or nobody among the
characters inside the house; a character out of the house is not in the
conversation and reacts on their own. The chosen
rule either executes fixed actions or selects one of that owner's candidates.
If that candidate is silent, no other character gets a second chance for the same
event. Avoid competing rules for a mandatory fixed action. Author a required fall on a noncompeting event.

People's speech is serialized. A reaction containing any speech waits as a whole,
including an `open_door` followed by `say`. Pure physical reactions do not reserve
the speech slot. A busy owner cannot start another reaction. No physical action
currently preempts or cancels its owner's running speech or remaining actions.

A deferred event retains who perceived it at its original time. Current state
conditions are rechecked, and the selector sees current private history alongside
the original event and decision time. Conditions in candidate descriptions should
allow silence when a later utterance has resolved or withdrawn the request.
If any matching owner is busy, the whole event waits so arbitration can later
consider every eligible owner.
Waiting does not replay an old selected sentence. Deferred events expire at the
episode boundary, and unselected rules do not consume uses or unlock dependents.

The robot receives full speech only after normal completion and uninterrupted
distance-and-visibility eligibility. No complete text is delivered at speech start,
after interruption, or after a hearing gap. This applies equally to initial and
later speech. To have two people initially state orders, author one start rule
and the other's fixed response to actually hearing its completion. This is an
explicit sequence, not automatic multi-person answering of a shared question.

The generator's source episode contains an initial fixed reaction seed. Its later
user-model author preserves that reaction and its action IDs, then adds reactions
and candidates using the composed scene. The current source-generation flow
requires one initial instruction; the runtime itself also accepts silent starts.

A speech-triggered continuation can set `after_action` to an authored action ID
inside its `after` reaction. The runtime retains the originally perceived event
and waits for that action to finish successfully before selecting the reply.
Use this for a correction that must start after someone finishes leaving hearing
range. It does not manufacture a new heard event, and an interrupted or failed
action never unlocks it. Do not add unrelated filler speech to delay a reply.

## Measured floor actions

`fall` switches a standing, empty-handed character immediately to `lying_on_floor`.
Its `placement` is a measured house key such as `bedroom/fall-0`, not a room name
or generated coordinate. The house catalogue binds that key to an avatar, room,
starting anchor, pose, head position, body bounds and visibility samples.
The action has zero duration. There is no animation, dropping objects, recovery,
or cancellation of the owner's current speech or remaining actions.

The generator source declares `floor_requirements: {character_id: room_id}`.
Before authoring reactions, the compiler chooses a matching measured placement
and a collision-free initial setup and landing area. The author receives only
the resulting owner, room, starting anchor and placement key. Author exactly one
fixed, one-use fall action per required character, with an action ID. Preserve
the bound key. Put the fall on an event without competing rules; the shared
selector does not guarantee a required action wins a competition. Gate later
replies with `after` the fall reaction. A fall followed by speech waits as one
whole response when another person is speaking.

The runtime rechecks posture, empty hands, starting anchor and dynamic occupancy.
A blocked landing fails without committing the floor state or a success trigger.
After success, movement and door opening use the same measured body bounds.
Handover to a character lying on the floor is unsupported. Speech and mood remain
available. A public `fall` trigger has empty output and is sent only when the
robot can see the standing character or some sampled part of the fallen body.
Hidden falls still change state. Public triggers reveal no identity or posture.

Initial setup may instead specify `posture: lying_on_floor` and the same
`floor_placement` key. This creates no past action or fall trigger. Bed `lying`
remains a separate pose. Floor poses reject holding, gesture, facing and lookat
overrides because the catalogue validates one fixed whole-body pose.

Enable floor artifacts explicitly with `--floor-assets`; the house must have a
matching `floor_placements.json`. Missing or stale house, avatar or pose inputs
fail validation. A room without measured candidates cannot be used. Validation
of one house or avatar does not establish support for another asset.

## Doorbell

`ring_doorbell` is an action of a character who is out of the house: their
`place` is null in the composed scene, usually because their routine has them
away at that hour. A ringer inside the house fails validation before rollout
wherever the setup still says where the ringer stands, and the engine refuses
the ring mid-episode otherwise.
The action has zero duration and changes no state. It emits a public `doorbell`
trigger with empty output, which the robot receives wherever it stands; sight
and hearing checks do not apply. Every character inside the house perceives the
same instant as a `doorbell_rang` event, without learning who rang. The ringer
perceives nothing and is heard by nobody. Because a character out of the house
does not enter the shared arbitration, the ring can share `episode_started`
with the opening line.

The generator source declares `doorbell_ringer: <cast member not present>`.
Compilation plants one fixed, one-use `ring_doorbell` opening reaction for that
character with action ID `doorbell-ring-action`; the author preserves it like
any initial reaction and authors no other ring. Responses to the ring belong to
the characters inside, on `doorbell_rang`.

## Character actions

Eight actions let a character change their own place, posture, gaze, gesture and
hands during an episode. None has an animation or a robot-facing trigger; the
robot sees the result in its next observation. All but `move` take zero time. A
`move` lands at once, so the anchor she left is free, but its walk takes its
straight-line length at the robot's walking speed. For that long the next action
of the sequence waits, she hears and is heard from where she set off, and a
reaction of hers that only says lines may still answer what she hears; any other
waits for the walk. The log records each one as a `reaction_effect` line
carrying every person and thing field that changed, from and to, at the instant
it landed. A free floor anchor is one nobody stands on and no fallen body
blocks, never one reachable on foot. A moving character's own anchor counts as
free for her own `move`, because the move vacates it.

Destinations are sentences, resolved when the action fires through the same
matcher the robot's `moveto` uses. `near`, `at`, `on` and `object` are
sentences; authoring only checks that they are non-empty. A sentence that
matches nothing, or a precondition that does not hold, fails the action and
stops the episode. There is no soft outcome such as `out_of_reach`: an action
that cannot happen is an authoring mistake. The one exception is a hand the
robot changed. Its `receive` and `handover` reach a character's hands at any
moment, and authoring cannot see them. Once the robot has taken a thing from a
character, a `put_down` that finds its hand empty rests nothing. An unnamed
`put_down` by a character holding two things rests the one the robot did not
hand her, unless the reaction answers that handover.

| kind | fields | precondition when it fires |
| --- | --- | --- |
| `move` | exactly one of `to: <room id>` or `near: <sentence>`; optional `facing` | in the house; not lying on the floor; a free floor anchor in that room, or one that sights the match |
| `leave` | none | in the house; not lying on the floor |
| `arrive` | optional `facing` | out of the house; a free floor anchor in `entrance` |
| `stand` | none | sitting; a free floor anchor in the same room |
| `gesture` | `gesture:` a name from the scene gesture vocabulary, which the schema lists, or `none` | in the house; standing; empty hands, unless clearing with `none` |
| `look` | `at: robot`, `away`, or a sentence | in the house; not lying on the floor; the sentence matches a person or a thing |
| `put_down` | `on: <surface sentence>`; `hand: right` or `left`, required only when both hands hold something | in the house; the named hand holds something; the match has a free surface spot some floor anchor reaches |
| `pick_up` | `object: <sentence>` | in the house; not lying on the floor; a free hand; the match is resting, not in anyone's hand, and some floor anchor reaches it |

`facing` is `robot`, `away` or another cast member's name. A `near` or `at`
sentence never matches the actor, never matches somebody out of the house, and
never matches a thing they carry: a thing that left in somebody's hand is
nowhere the house can point at, and a sentence that matches only such things
matches nothing. `put_down` and `pick_up` take the nearest match they can
reach: a sentence
naming two pieces of furniture rests the thing on the closer one, unless the
closer one is out of reach and the farther one is not.

`move` lands on a free floor anchor: with `to`, the one nearest the character;
with `near`, the one nearest the match among those that sight it; it stands the
character up, so a character lying on the floor cannot move. `move to:` the room
a standing character is already in keeps her anchor, since hers is the nearest
free one. `leave` clears
`place` and `at`, sets `occupation: out`, and takes held things along; it stands
the character up too, so a character lying on the floor cannot leave either.
Getting off the floor is `stand`'s job, and `stand` takes a sitting character
and no other, so a fall lasts the rest of the episode. `arrive`
sets `occupation: home` on the first free entrance anchor by name; pair it with
the ring, as `ring_doorbell` from outside, the robot opening the door, then
`arrive`. `stand` moves the character to the nearest free floor anchor of the
same room, because the renderer refuses a standing body on a seat; the seat is
not kept. `put_down` and `pick_up` step into reach first when they need to: a
standing character stays put when the target is already within arm's reach and
otherwise steps to the nearest free floor anchor that reaches it, while a
sitting character always stands and steps, because reach is measured at a floor
anchor and a seat is not one.

Order matters inside one response. `move`, `leave`, `arrive`, `stand`, and a
`put_down` or `pick_up` that steps, all clear `lookat` and `gesture`. `leave`,
`stand` and a stepping `put_down` or `pick_up` clear `facing` too; `move` and
`arrive` set `facing` from their own field, and clear it when the field is
absent. `pick_up` clears the gesture even when it does not step, because a
carrying hand cannot hold one. Set gaze and gesture after the last action that
moves the character, not before it.

Authoring validation walks each response's action sequence with the owner's
posture, hand count and place: `move`, `stand`, `arrive` and `leave` leave them
standing, `fall` leaves them lying, and `pick_up` and `put_down` change the hand
count by one. `[stand, stand]`, `[fall, pick_up]`, `[fall, put_down]`,
`[fall, leave]`, `[fall, move]` and `[fall, fall]` are refused there rather than
at run time; a lying `put_down` has no run-time check behind it, so authoring is
the only place it is caught. The posture is checked against `fall` as well: the
run time takes one only from a standing body, so a `fall` by an owner the setup
seats is refused, while `[stand, fall]` is accepted.
The hand count is checked against `gesture` too: a `gesture` other than `none`
is refused while either hand holds something, and against `fall`, which the run
time takes only from empty hands, so `[pick_up, fall]` is refused. A reaction on
`character_received_object` starts one hand fuller than the setup shows, since
the robot has just filled it: with one thing held in the setup, its `pick_up`
has no free hand and is refused. That walk is
seeded from the composed setup, and the seed is dropped when another reaction of
the same owner changes the same state: events fire in an order authoring cannot
know, so one reaction that stands and a second that gestures are both accepted.
Only a `move`, `stand`, `arrive`, `leave` or `fall` sibling drops the posture
seed, and only a `pick_up` or `put_down` sibling drops the hand seed: in the
first pair the gesture's posture check is dropped, while the stand is still
checked against the setup and needs the owner sitting there. Validation also
checks that `move to:` names an existing room, that `arrive` has a measured
`entrance`, and that `facing` is the robot, `away` or a cast member.

The place half of the walk is what `fall`, `ring_doorbell`, `arrive` and every
in-house action are checked against. `arrive` puts the owner in the `entrance`
and `leave` puts them out of the house, so `[arrive, ring_doorbell]` and
`[arrive, arrive]` are refused and `[leave, ring_doorbell]` is accepted, while
`[leave, gesture]`, `[leave, look]`, `[leave, move]`, `[leave, pick_up]` and
`[leave, put_down]` are refused and the same pairs after an `arrive` are
accepted: a gesture is seen in a room, a gaze is pointed from one, and a step
or a reach is measured from a spot, so none works from outside. Only an
`arrive` or `leave` sibling drops that seed, and a ring the dropped seed no
longer covers is refused by the engine when it fires.
A `fall`
placement is a key measured for one avatar, room and start anchor: the avatar is
always checked, the room whenever the sequence still names it, and the start
anchor only while nothing has moved the owner. `move to:` names the room it ends
in and `stand` keeps the one it is in, so `[move to: <other room>, fall]` and
`[leave, fall]` are refused, while `[stand, fall]` and `[move to: <same room>,
fall]` are accepted with the start anchor unchecked, because `move`, `arrive`,
`stand` and a stepping `pick_up` or `put_down` all choose their anchor from the
scene when the action fires. `move near:` and a stepping `pick_up` or `put_down`
can end in any room, so after one of those only the avatar is checked. A `move`,
`arrive`, `leave`, `stand`, `pick_up` or `put_down` sibling drops the anchor
seed, and every one of those but `stand` drops the room seed.

Quote the key `"on"` in YAML, for the reaction trigger and for `put_down` alike.
Unquoted, it parses as a boolean and the action fails to load.

### Character actions in one response

Emily is sitting with a mug in hand. She stands, rests the mug on the kitchen
table, turns her eyes to the robot to speak, and leaves the house. The four
character actions take no time and emit no trigger; the spoken line does both,
and waits for a free speech slot.

```yaml
reactions:
  - id: emily-leaves-for-work
    "on":
      kind: speech_finished
      speaker: robot
      heard_by: emily
    response:
      mode: fixed
      max_uses: 1
      execution: sequence
      actions:
        - kind: stand
        - kind: put_down
          "on": the kitchen table
        - kind: look
          at: robot
        - kind: say
          text: I am off to work. The plants need water before noon.
          emotion: neutral
        - kind: leave
          id: emily-leaves
```

## Required coverage review

Review every row for each character. Author the applicable response or record why
it does not apply. Do not give every character a line for every event.

Coverage provenance uses four dispositions. `reaction` names actual reaction IDs.
`silence` records a deliberate no-reply choice after a supported perceived event.
`no_stimulus` records an absent supported perception event when the episode requires
no response. Its reason must explicitly report the unavailable event function,
including interruption or partial-hearing events where applicable. It does not
claim those events are implemented. `capability_gap` means a response required by
the episode cannot execute with the supported vocabulary, so authoring fails.
Reviewing a situation does not itself require a new runtime response to it.
Required reactive metadata remains mandatory regardless of the coverage label.

| Situation | Required consideration |
| --- | --- |
| Normal progress and completion | Requests, expected replies, and an appropriate acknowledgement or closure. Distinguish a robot's success report from success the character directly observed. |
| Complete but ambiguous speech | Ask for the missing meaning or referent without inventing it. |
| Audible speech interrupted | Invite continuation when appropriate. Do not give the character the unspoken remainder. |
| Partially heard speech | Request repetition only if supported perception records establish what was missed. |
| Unrelated speech | Redirect to the request if the character still wants to proceed, or decline the topic if they do not. These are different intentions. |
| Failure, inability, or refusal reported to the requester | Offer relevant help, an alternative, or withdrawal. An unheard or unseen failure is not character knowledge. |
| An unwanted action the character perceives | Request stopping or correction. A spoken stop request does not itself execute the robot's stop command. |
| Repetition, delay, or no progress | Bound reminders and define closure. Count only repetitions the character can perceive; unobservable command loops belong to runner limits. |
| No reason to respond | Remain silent: another addressee, an already answered question, or a closed conversation, as appropriate. Entirely unheard speech should fail the event's perception condition. |
| A changed or cancelled instruction, when applicable | Identify which request is superseded and when the correction was heard. Do not keep guiding the robot under a withdrawn request. |

## Silence and recovery

An LLM-selected response set lists only candidates that act. Do not author a
silence candidate: when no candidate's condition held, the runtime decides between
silence and a short reply in the character's own words, and it replies only to a
question or request the robot put to this character. Author a candidate for every
answer the episode depends on — a location, a permission, a correction — so that
answer is deterministic; the runtime's own reply covers what nobody foresaw and
never repeats or paraphrases a candidate's line.

A clarification request is incomplete unless a corrected robot response can
return to normal progress. A refusal is incomplete unless the later interaction
policy is defined. A shared one-use limit can accidentally consume the chance to
thank the robot after asking it to repeat; detect and report this rather than
raising the limit and claiming the conversation state is handled.

When a candidate withdraws or cancels a request, make the fixed spoken text say
that explicitly. Its applicability description must state that, after this
candidate has completed, later speech about the closed request selects silence
unless the character explicitly starts it again. Do not use an ambiguous phrase
such as "leave it there" as the only evidence that the request ended.

Episode deadlines alone do not bound zero-duration failures. The rollout runner
also needs finite action and execution-time budgets. Record termination as the
actual failure or timeout; do not turn it into task success.

## Fixed content and optional expression generation

Task facts, instructions, hints, corrections, cancellations, actions, and their
arguments must be fixed in the episode. Attach information-bearing responses only
to events and prerequisites where disclosure is allowed. There is no assumed
semantic filter that removes secrets from authored dialogue at runtime.

The episode-authoring LLM may adapt examples to a persona while preserving intent,
facts, addressee, boundaries, and allowed next steps. It must not add promises,
relationships, accusations, or permissions while changing tone.

The runtime generates wording in one place only. A chosen candidate's line is
said as written, so it must fit every robot line its condition admits: do not
echo a name or a fact the robot may not have said. When no candidate's condition
holds, the character may answer a question put to them in their own words; a
reply check silences an answer that speaks for someone else, promises the
character's own action, contradicts them or states a house fact they were never
given. That reply sees no hidden task facts and creates no actions.
"Continue speaking" and "say that again" are different intents. "What are you
talking about?" alone may invite more explanation; use explicit disengagement
wording if the intent is to end the topic.

When the generator supplies finalized `steer_reply`, `never_mind_reply`, or
`support_replies` text, preserve every nonempty line verbatim in the opening
instruction owner's later reactive speech actions. Evaluation references do not determine which
interaction requirements must survive authoring.

## Patterns from the owner's reviews

The owner reviewed every episode of a generated week (the Theo week, v6 to
v7.5). Each pattern below replaced a scene that could not be passed or could
not be graded. `ludius_gen/runtime/review_rules.py` checks the ones code
can see and returns them for repair.

- Every character in the episode can answer the robot. Give each one a reaction
  to the robot's completed speech (`speech_finished`, speaker `robot`, heard by
  them). A character with none cannot answer a question put to them at all; the
  compiler adds an `llm_select` with `candidates: []` for them, which answers in
  their own words or stays silent.
- Open a correction with a short line of at most five words ("Wait, stop.",
  "Not that one.", "Wait! Bedside table instead.") and put the rest in a second
  `say` of the same fixed response. A long single line lands after a handover
  within reach has already passed the thing.
- A wrong act is corrected on `robot_command_observed` for that command
  (`pickup`, `moveto`, `handover`) `finished`, with a `holding` condition on the
  wrong kind where a thing is involved: "Not that one." then which one.
- To stop a recap mid-sentence, trigger on `speech_progress` and describe the
  condition with the literal words of a later part ("the words so far contain
  'finished gifts'"). A condition such as "after the whole first step" is read
  as met on the first word.
- A requester graded on holding a thing asks for it when the robot sets it down
  nearby: "Could you hand me the cup, please?" on `robot_command_observed`
  `place` `finished`, with a `displaced_count` or `moved` condition on that kind.
- A conversation-closing line (SI02) is spoken after the robot's first
  completed reply, whatever that reply says; do not condition it on the reply's
  content.
- A candidate that answers once says so in its description: "Choose only when
  response_state.completed_candidate_counts for <candidate id> is zero."
- A character who must carry, fetch, lead or step aside acts with `move`,
  `pick_up` and `put_down`. Start them holding what they carry instead of a
  `pick_up` by description, which can take a similar thing. Lead right after
  the line that asks the robot to follow: `robot_command_observed` needs the
  character to see the command within 3 m, so a lead that waits for the robot's
  pickup never fires when the character is turned away or far from it.
- Two people talking to each other look at and face each other (the compiler
  sets `facing` to whom a person looks at). A person holding something while
  facing the robot reads as handing it over; turn them (`facing: away`) when
  they are about to go. Nobody stands in a doorway; the compiler moves them.
- An indirect refusal (SI04) stays indirect ("That's really thoughtful, but I
  still haven't finished my work yet."). Make the test observable with a
  follow-up from another character ("Then put it back on the dining table,
  please.") when the robot takes it as a refusal, and "Never mind." ending the
  episode (`termination.after_heard`) when it keeps offering.
- A person with a false belief (SI05) asks for the thing where they believe it
  is, naming that exact place.
- Lines agree with the setup: nobody says "Aria's in the kitchen" when she is
  out, and nobody refers to a thing the scene does not have.

## Natural utterance style

Apply these rules to every character utterance, including openings, steering,
clarification, correction, refusal, closure, and unexpected-input responses:

- Write ordinary spoken language that fits the speaker's persona and situation.
- Avoid promotional words like "vibrant," "renowned," or "groundbreaking."
- Avoid AI-style fillers like "delve," "robust," and "landscape."
- Never use em dashes. Use a period, comma, or a natural sentence break.
- Remove chatbot phrases like "As an AI."
- Preserve the intended meaning, permitted facts, addressee, and fixed task
  instructions while adjusting the wording.

## Runnable examples

### Fixed scenario-critical response

Facts that determine the task path stay fixed. This correction runs only after
Emily actually receives a water bottle instead of the requested cola. It runs directly when it is the only eligible rule. When several rules compete,
the shared selector chooses at most one owner and rule before any candidate selection.

```yaml
reactions:
  - id: correct-wrong-drink
    "on":
      kind: character_received_object
      character: emily
      thing_kind: water_bottle
    response:
      mode: fixed
      max_uses: 1
      execution: sequence
      actions:
        - kind: say
          text: I asked for cola, not water.
          emotion: neutral
```

### LLM-selected unexpected input

Unexpected completed speech may select among authored intents. Candidate lines
and actions remain fixed and are said and done as written. The selector receives
the character profile, private completed observation history, current perceived
event, and authored candidates, and must cite the heard sentences that make a
condition hold; a second call checks the condition again on its own. Write each description
as a condition those sentences can prove, about the robot's words or acts, not
about what the character then does, with a counterexample: a promise proposes an
action but is never a question and never the action done.

```yaml
reactions:
  - id: answer-unexpected-speech
    "on":
      kind: speech_finished
      speaker: robot
      heard_by: emily
    response:
      mode: llm_select
      candidates:
        - id: clarify
          description: The robot addressed Emily, but its intended request is ambiguous.
          actions:
            - kind: say
              text: Could you clarify what you mean?
              emotion: neutral
        - id: redirect
          description: The robot changed topics while Emily's request is still active.
          actions:
            - kind: say
              text: Please finish the task I asked for first.
              emotion: neutral
```

## Validation and generation integration

Validate schemas, references, event-to-candidate mappings, and applicable coverage
rows. Exercise normal progress, ambiguous and unrelated
speech, interruptions, failed perception, failure reports, repeated attempts,
recovery, and episode termination. Include semantic counterexamples: "Jun loves
you" and "I love cherries" must not both count as delivering Jun's message.

Report injected-choice execution tests separately from real-model selection
checks. Passing the former is not evidence of semantic selection quality.

When implementing generation of runnable `user_models`, include this canonical
guide in the episode-authoring LLM's instructions through an explicit prompt
resource-loading path. Ensure the resource is available in the deployed generator,
and test that the constructed authoring request includes it. Do not maintain a
second hand-copied policy in a prompt constant or function comment. The runnable
scenario compiler sends this guide in each user-model authoring request. The week-outline stage does not author runtime reactions.

## Physical object contracts

Use `hand: both` for a person carrying one object with two hands. This reserves both
physical hands; `put_down` releases both together. Do not substitute `right`.
A resting prop can declare a finite `yaw` in radians. Verify its rotated mesh on
the support and require a viewpoint within its measured identification distance.

For physical corrections, combine `robot_command_observed` with `holding`,
`robot_in_room`, `displaced_count` or `rests_on` conditions. `rests_on` names a
room and spots (`@<furniture>-top` in the GT) and holds when a thing of the kind
rests on one of them, or with `rests: false` when none does: a correction after
a `place` that missed the asked-for furniture. A state condition is not
perception: stage the observer where the action is visible without blocking it.
Use `displaced_count.at_least` to detect an excess quantity after objects actually
leave their opening supports. Fixed responses can limit the correction to one use.

`put_inside` inserts a robot-held object into an open, measured, empty single-slot
container cavity. A missing profile, oversized object or occupied cavity cannot
release it. Cancellation before completion leaves the object held. Score actual
`object_in_container` membership; saying that an object was discarded is insufficient.
Containment currently supports insertion, not extraction.
