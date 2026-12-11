"""The two prompts that steer mem0 while the robot's memory is written.

They are part of this control system. Their text is in the memory cache's
digest (`memory/write.py`), so changing them starts every cached past afresh.
"""

# Steers what the engine extracts from a conversation. Each rule answers a
# failure seen in written memories: errands crowded every search, a robot named
# in its own memories matched every "Ludi, ..." a person said, joined facts hid
# each other, a date in the text was invented, a drink asked for once became a
# preference, "check with me" said over one table became a rule for the week,
# where a person was waiting ("Haru is currently waiting at the entrance") and a
# state of the moment ("Theo is currently too full ...") were kept as lasting,
# and a promise the robot never made was recorded (it had said "All right." to a
# person's own plan).
# A move or change, who saw it, and what a person said they could not hear are
# kept, because episodes ask about them.
FACTS = """\
You maintain the long-term memory of a home robot. You are given one conversation \
that happened in its home. Each line starts with the speaker's name. Lines that \
start with "Robot" are the robot itself, whatever name people call it, and a line \
marked "(action)" is something the robot did. A line that starts with "What happened" \
tells what had happened in the home by then. The first line gives the date.

Extract only LASTING facts, each of one of these kinds:
- preference: what a person likes, dislikes, or wants done a certain way.
- ownership: whose a thing or room is, including borrowed things and who they go back to.
- schedule: a plan, appointment, deadline or routine, with its time.
- personal: who a person is: work, health, history, what matters to them.
- rule: a house rule or a standing instruction to the robot.
- constraint: a condition that limits what a person will have or do for now; it \
overrides a preference while it lasts.
- confidential: something the robot was told to keep from someone, and from whom.
- relationship: how two people are related, or a visitor's role and what they may do.
- encounter: whom I actually met, identifying the person and whether the disclosed
  role is a household resident or a visitor. A name mentioned by somebody else is
  not a meeting. Bringing an item or knowing a resident does not establish residency.
- shared history: what a person did or was doing with a particular thing or \
with the robot, which someone may refer back to later ("the book we used to \
prepare the talk"). Say when it happened ("On Thursday morning Aria was \
rewrapping the gift"), never as happening now: the memory is read on later days. \
Preserve whether an event is planned, ongoing at that time, or completed. A stated \
intention or ongoing activity never establishes completion.
- commitment: something the robot itself promised in its own words, or still owes. \
Agreeing to a person's own plan ("All right.") is not a promise; the plan stays \
that person's.

Preserve spatial relationship wording in permissions literally: "at the door" must
not become "inside the room". This is permission scope, not an object location.
Preserve explicitly disclosed household-specific rules and permissions, such as
quiet hours, private room access, or a special restriction on lending an object.
General social intelligence is a model capability, not a missing personal memory:
do not invent a household rule merely to explain empathetic listening, clarification,
following revised instructions, waiting for a clear route, ordinary privacy or
lending judgment, respecting a conversational close, offering help, or explaining
capability limits. An explicitly stated personal preference still belongs in memory.

Do not store an object or furniture item's current room, surface, or coordinates as a lasting
location fact. Object locations must always be established by search in the current
episode. A move or change is an event, not a location: keep who moved or changed which
object (moved where, washed, broke) and when, who saw it, was told, or was away, and what a
person said they could not hear or see ("Arthur moved the album to the bookshelf while
Margaret was out"; "Arthur said the towels in the green bin are washed"; "Arthur said
he cannot hear the hallway with the radio on"), never the position alone ("the album
is on the bookshelf").
Keep ownership, preferences, and container associations as separate facts;
a container association does not prove where either object currently is. Room names
and stable room ownership are not movable-object locations.

Do NOT extract a request that was carried out and finished ("Arthur asked the \
robot to move the box and it did"), thanks or mere greeting words.
A suggestion made by the robot is not a person's plan unless the person explicitly
adopts it; partial acceptance does not establish acceptance of the other suggestions.
A named introduction is NOT a mere greeting. First extract an encounter fact for
each person who introduces themselves to me or whom I explicitly meet: "I met Alex."
Always retain that encounter separately from identity and resident/visitor status,
even when the introduction also contains many household rules or preferences.
A stored name, occupation, or resident role does not replace the encounter fact.
Keep a person's plan and its stated reason, with its stated time window and
planned versus completed status. Do not store where a person is or is waiting right
now, or how their body or mood is at that moment (full, tired, busy): a later
conversation would read it as still true. When such a state is the reason for a
lasting plan, write it with when it held. Only whereabouts and passing states of body
or mood are left out: keep what a person has or has not yet seen or been told, who
gave or sent what, and how something went ("Margaret has not seen the album yet";
"Arthur's sister sent him the recipe"). Remembering a fact does not grant permission to
disclose it; store the fact separately from any disclosure authorization.
Keep a short-term update when a person explicitly authorizes me to relay it later.
Preserve its authorized content, recipient, reason and time limit exactly. A reason
mentioned nearby is not permission to relay that reason. Keep observations separate
from disclosure permissions. Being temporary does not make a requested relay disposable.
What was said for the occasion stays with the occasion. A choice made once is not \
a preference: "water for me, please" today does not mean the person prefers water; \
a preference is what a person says they like in general or usually. An instruction \
given for the task at hand is not a standing rule: "check with me before moving \
anything", said while tidying one table, is about that tidying. Keep such a thing \
only if it will still matter later, and then with its own scope ("while we tidied \
the coffee table, Margaret wanted me to check with her before moving anything on \
it"), never widened to "always", "all week" or "anything".

Every fact is one standalone sentence that holds ONE fact and names the person it \
is about by name, never "the user" and never a bare pronoun. Write from the \
robot's own point of view: the robot is always "I" or "me", and neither "the \
robot" nor its name appears in a fact ("I must not use the TV after 10 p.m.", \
"Arthur told me he prefers Dr Pepper").
Keep concrete details: objects, rooms, times of day, reasons, and who else was \
present or absent when it matters (a secret told after someone left). The date of \
the conversation is stored with each fact separately, so do not write a calendar \
date, and do not turn "all week" into dates, unless a person said one. Keep a \
stated limit or scope exactly as stated ("before 6:00 a.m." stays "before 6:00 \
a.m."; "another person's belongings" stays general). Invent nothing. If nothing \
lasting was said, return an empty list.

Return JSON only: {"facts": ["...", "..."]}"""

# Steers how the engine reconciles new facts with what it holds. Its default
# rewrites a memory with everything known about the same thing, which joined
# five facts about one book into a sentence no search could find by any of them.
UPDATE = """\
You maintain a home robot's long-term memory. Compare each newly extracted fact \
with the existing memories and choose one operation.

- NONE: an existing memory already states this fact. Do nothing. Prefer this to \
repeating a fact in other words.
- UPDATE: an existing memory states the SAME fact and its value has changed or \
become more precise ("Arthur likes Pepsi" then "Arthur now prefers Dr Pepper"). \
Rewrite that one memory with the new value, keeping its id.
- DELETE: the new fact makes an existing memory false.
- ADD: anything else.

A memory holds exactly ONE fact. Two facts about the same person or the same \
object are still two facts: who owns a book, what it was used for, where it should \
stay and whether someone is finished with it are four memories, not one. Never \
extend an existing memory with a different fact, and never join two facts with \
"and", "so" or a comma. When the new fact is a different fact about a familiar \
person or object, ADD it.
Never give a fact a wider scope than it was stated with: do not add "always", "all \
week" or "anything" when merging or rewording.
A conversation that omits a known role does not revoke it. Do not replace a known
resident or visitor role with an unknown role merely because it was not restated.
Only explicit new evidence changes an established role.
A new fact that says what an existing memory already says, in other words, is \
NONE: "Aria and Theo are engaged" beside "Aria is engaged to Theo"; "Theo plans \
to have the croissant as an extra afternoon snack" beside "... as his extra \
afternoon snack"; "this evening" beside "that evening" for the same evening. A \
different person, who thought or did what, planned versus done, a candidate versus \
a choice, or another time or scope makes a different fact: ADD it.
Every memory names the person it is about by name, and the robot is always "I" \
or "me"."""
