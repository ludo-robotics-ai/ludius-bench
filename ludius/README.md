# ludius

A benchmark for the social intelligence of an embodied VLM agent. A robot
lives seven simulated days in one house with two or three people. The
benchmark asks whether it notices what nobody said out loud, keeps what it was
told once, and acts for this person rather than for people in general.

Paper: [LUDIUS: A Benchmark for Embodied Social Intelligence in Everyday
Human-Robot Interactions](https://arxiv.org/abs/2611.34328) (arXiv:2611.34328).

- The benchmark covers 15 social-intelligence skills.
- It has six editions, each a simulated week. Three household editions (an
  older married couple, an engaged couple, two roommates) cover all 15
  skills. Three special editions cover multi-party management, safety, and
  context-specific norms.
- The weeks hold 750 scored episodes, plus unscored context episodes that
  set up later ones.
- Scoring uses simulator state and event checks, plus an LLM judge for
  dialogue rubrics.

How the package is built:

- A **scenario** (one week) is one house, one cast and their episodes. It is
  content under `scenarios/<name>/`. No module under `src/` names a person, a
  house or an episode.
- The simulator renders each observation as a 360 x 180 degree panorama with
  Blender Cycles (`bpy`), from just above the head of a Unitree G1.
- Scoring reads only what serve writes: its log and the evidence it seals for
  each episode (see [Score a run](#score-a-run)).

The big picture is in [`docs/overview.html`](../docs/overview.html).

## Where it stops

- The benchmark exposes four calls: read the observation, read events, issue
  a command, advance to the next event. It also serves the week's earlier
  scenes (`/history`).
- It names no tool, decides nothing about what opens a turn and keeps no
  memory. The control system under test does all of that.
- It does not run a model for the robot. The example control system and the
  runner that drives a week are in [`../ludius-agent`](../ludius-agent/README.md)
  (`ludius-eval`).
- It does not generate weeks. The week generator is
  [`../ludius-gen`](../ludius-gen).
- Scoring reports per-episode verdicts and scores. A separate command
  averages them into success rates (see [Success rates](#success-rates)). It
  does not weight skills or combine counter pairs.

## What you need

- [uv](https://docs.astral.sh/uv/) and Python 3.13 (`bpy` 5.1 is cp313 only).
- A C compiler and libc headers (`gcc`, `libc6-dev` on Debian): `uv sync`
  builds `quickjs` from source.
- On Linux, the X11 and GL libraries Blender loads. [`Dockerfile`](Dockerfile)
  lists them.
- Network access to the public Hugging Face dataset
  `ludo-robotics/ludius-bench`. No token is needed; one in `HF_TOKEN` or
  saved by `hf auth login` is used if present.
- An OpenAI-compatible chat endpoint for the benchmark's own models (see
  [Model endpoint](#model-endpoint)).
- Disk: a house is about 440 MB, the robot about 30 MB, the avatars about
  200 MB. None of it is in git.

## Install

From this directory:

```bash
uv sync --frozen --group ui      # serve and the debug page
uv sync --frozen --group dev     # also the test suite
```

## Install a week

A staged week is one command. It brings the scenario, its house, the grasp
bake and the assets version the week runs with:

```bash
LUDIUS_SCRATCH=~/work/ludius/<week> .venv/bin/python tools/fetch.py week <week>
LUDIUS_SCRATCH=~/work/ludius/<week> .venv/bin/python tools/fetch.py week <week> --version <version>
```

- Without `--version` the newest staged version is fetched.
- `--ref` (default `main`) is the dataset's branch, tag or commit. One
  install reads the one commit it names when the install starts.
- The first line printed names the week's scenario id. That id is the
  directory under `scenarios/` and the `--scenario` you pass to serve.
- Where files land:
  - the scenario: `scenarios/<scenario>/`
  - the house and the grasp bake: the scratch folder (`LUDIUS_SCRATCH`,
    default `~/work/ludius/`)
  - the assets: `assets/`, with their version in `assets/VERSION`
- Every file is checked against the week's manifest. A file already in place
  with other bytes is refused, never replaced. A rerun over a complete install
  changes nothing.
- Each week's grasp bake is its own. Give each week its own `LUDIUS_SCRATCH`,
  and use the same value when you fetch it and when you run it.
- A week that needs another assets version than the installed one is refused.
  Delete `assets/` and fetch again to switch.

## Model endpoint

The people, the matcher (which resolves the robot's words to things) and the
scoring judge all call one OpenAI-compatible endpoint:

| variable | meaning |
| --- | --- |
| `LUDIUS_LLM_BASE_URL` | base URL, for example `https://openrouter.ai/api/v1`; `/chat/completions` is appended |
| `LUDIUS_LLM_API_KEY` | its key |
| `LUDIUS_LLM_MODEL_PREFIX` | optional; a prefix ending in `/` that the endpoint puts before OpenRouter ids, for example `openrouter/` |

- The first two are required once a call is made.
- Models are named by their OpenRouter ids. Each request carries the model's
  reasoning effort and the OpenRouter providers it was measured on
  (`chat.OPENROUTER`).
- With a prefix set, pass model names on the command line without it. A name
  that already carries it is refused.

## Render device

`LUDIUS_RENDER_DEVICE` picks the Cycles device: one of `METAL`, `OPTIX`,
`CUDA`, `HIP`, `ONEAPI`, `CPU`.

- On macOS the default is `METAL`.
- Anywhere else there is no default, and the renderer refuses to start until
  you set one. On an NVIDIA GPU use `OPTIX` or `CUDA`. `CPU` works everywhere and is much slower.
- On macOS the renderer turns off Cycles' Metal binary archives before it
  selects the GPU, to avoid a crash in that cache path. Startup may take
  longer as a result.

## Run serve headless

`serve` is the HTTP surface a control system drives. One process is one run.

```bash
uv run --frozen --group ui python -m serve --scenario <scenario> --history
uv run --frozen --group ui python -m serve --scenario <scenario> --episode <episode> --history
uv run --frozen --group ui python -m serve --scenario <scenario> --list-episodes
```

This command line is a contract: the runner in `ludius-agent` launches
exactly it, one process per episode.

| flag | meaning |
| --- | --- |
| `--scenario` | the scenario to run (required) |
| `--list-episodes` | print the week in run order as JSON (`[{"day", "episode"}]`) and exit; builds nothing |
| `--episode <id>` | run this one episode; the run ends with it |
| `--first-episode <id>` | start at this entry after validating the whole scenario |
| `--history` | answer `/history` from the scenario's `grading.json`; without it `/history` is 409 |
| `--port` (default 8770), `--host` (default `127.0.0.1`) | where to listen; `--host 0.0.0.0` in a container |
| `--fd <n>` | serve an already bound loopback TCP socket passed by the launcher, instead of `--port` |
| `--human-model <model>` | the model that plays the people (default `z-ai/glm-5.3-flash`; also accepts `deepseek/deepseek-v4.1-flash-1017`, or either id after a name ending in `/`). The matcher always uses `z-ai/glm-5.3-flash`. |
| `--no-renderer` | serve the whole loop without Blender; every call works except the picture |
| `--width`, `--samples` | render resolution and Cycles samples; both are part of the run's identity |
| `--run-dir` | where the run's log lands (default `tmp/serve/<scenario>-<timestamp>/`) |

### HTTP routes

Bodies are JSON. Status 400 means the request is invalid or the world
refused it, with the reason in `detail`; 409 that serve refused it in its
current state, such as a command whose resource a running command holds. The view routes also answer 404 and 503 as listed below.
Any other error status is a server failure: the run is over.

| route | request | answer |
| --- | --- | --- |
| `GET /observation` | | `{"clock": {"date", "day", "time"}, "running": [command ids], "room", "held": {"left": bool, "right": bool}, "busy": [resources], "position": [x, y], "view": "/view/<key>"}`. Moves no clock. |
| `GET /event` | | `{"event": <event> or null}`: the event the last advance answered. Before any advance, the event the first episode opened with: that episode starts when serve boots. |
| `POST /issue` | `{"command": <name>, "arguments": {...}}`; `arguments` defaults to `{}` | `{"command_id": "c<n>"}`. The outcome arrives later as a `command_result` event. 400: no `command`, an unknown command, invalid arguments, a refusal by the world (a sentence that matches nothing, no free hand, a room without that device, stopping an unknown ID), before a later episode's first `POST /advance` (the first episode starts when serve boots, a later one on the advance that reaches its opening) or after it ended. 409: refused, because the command needs a resource a running command holds (see `busy`). |
| `POST /advance` | no body, or `{"until": <ISO time>}` | `{"event": <event> or null}`. Runs to the next event. With `until`, an answer of null means nothing happened up to `until`, and the clock is parked there. 400: `until` is not an ISO time, or is before the clock. |
| `POST /forfeit` | | `{"event": <event> or null}`, as the advance that ends an episode. The control system gives the episode up: it ends at the clock and is sealed with `termination.reason` `forfeit`, and scores `forfeit`. 409: the episode has already ended. |
| `GET /commands` | | each command's name and its arguments' JSON Schema |
| `GET /environment` | | `{"rooms": [{"name", "label"?, "doorstep"?, "curtains", "television"}], "household_norms": {id: text}}` |
| `GET /view/<key>` | | the frame as PNG. 404: no observation handed out that key. 503: no renderer. |
| `GET /view/<key>/faces` | | `{"faces": [{"person", "box": [x0, y0, x1, y1]}]}` in that frame's pixels; 404 and 503 as above. Boxes come from where the renderer placed each head, not from detection. A face turned away from the camera, or mostly hidden, has no box. A face straight behind the robot spans both edges of the frame and comes back as two boxes with one name. |
| `GET /history` | | `{"scenes": [{"on", "at", "place", "turns": [...]}]}`, oldest first. A spoken turn is `{"speaker", "kind", "text"}`, a story turn `{"kind": "story", "text"}`. 409: serve runs without `--history`. |
| `GET /identity`, `GET /log` | | what run this is, and the run's full record (JSON lines) |
| `POST /finish` | | `{"finishing": true}`; ends the process, for a runner that did not start it |

- An event is one of three kinds, named by its `kind`, each with `event_id`
  and `time`:
  - `command_result`: `command_id`, `command`, `output` (the outcome word)
    and `reason` (a sentence, or null);
  - `trigger`: `trigger` (what happened) and `output`, an object of
    strings. `speech` is described below. `doorbell` (heard anywhere in the
    house) and `fall` (sent only when the robot can see the
    person fall) carry an empty `output`;
  - `scene_transition`: the next episode's opening, with
    `cancelled_command_ids`. Only a run of more than one episode has it.
- How a run ends: once its last episode is over, `POST /advance` answers
  `{"event": null}`, and null to every advance after it. There is no end
  event. With `until`, null also means only that nothing happened up to
  `until`, so a null is the end when the advance had no `until`, or an
  `until` at or after `ends_at` in `/identity` (the authored end of the
  run's last episode; an episode can end earlier). `ludius-eval` advances
  with `until` set to `ends_at` and stops at the first null. In a run of
  several episodes, each later episode opens with a `scene_transition`.
- `/history` holds every calendar entry before the running episode as the
  robot acted rightly in it, plus the `story` of the running episode and of
  every entry it follows. It moves no clock.
- The log and the identity carry the unmasked ground truth. A runner archives
  both and must never hand them to the system under test.
- A speech event is a `trigger` named `speech`. Its `output` is `text` and
  `speaker` (the speaker's cast key), plus `"heard": "partway"` when the robot
  heard only part of the line; `text` is then the words it heard. The
  benchmark names the speaker so that a score does not depend on the solver's
  speaker recognition.
- An episode can end before its authored end. When its scenario sets a
  command budget, every `POST /issue` counts against it, refused requests and
  `stop` included; once it is spent, the episode ends when the last admitted
  command finishes. Other authored limits (simulated time, dialogue
  exchanges, an observation window) end it the same way. None of these
  limits is served to the robot.

### Commands

`GET /commands` serves each command's arguments. What it does not serve:

| commands | holds | span | outcome words |
| --- | --- | --- | --- |
| `say` | voice | the words' length | `success`, `failed` |
| `search`, `moveto`, `turnto` | legs | the walk's length | `success`, `failed`; `not_found` (search), `cannot_find` (moveto, turnto) |
| `pickup`, `place`, `put_inside`, `handover`, `receive`, `knock` | legs, hands | 1.5 to 4 s | `success`, `failed`; `out_of_reach`; `no_room` (place, put_inside) |
| `wave_hands`, `explain`, `suggest`, `cheer`, `thank`, `thumbs_up`, `shrug`, `bow` | legs, hands | 5 s | `success`, `failed` |
| `lights_*`, `tv_*`, `speaker_*`, `heating_on`, `cooling_on`, `climate_off` | nothing | 1 s | `success`, `failed` |
| `open_curtains`, `close_curtains` | nothing | 5 s | `success`, `failed` |
| `vacuum` | the house's one vacuum | 300 s | `success`, `failed` |
| `stop` | nothing | at once | `success`; the stopped command's own result arrives at the same instant, with reason `stopped` |

A command whose resource a running command holds is refused with 409 (see
`busy`). `stop` frees its target's resources when it is issued, so stopping a
line and saying another in the same turn is admitted.

### What the robot can perceive

- Speech is heard anywhere in the speaker's room. Between rooms it carries
  up to 3 m, measured through open doorways. A closed door blocks it;
  furniture does not.
  A listener is fixed at a line's first word, so leaving partway means hearing
  part of it. A person's line reaches the robot when it ends.
- Every other robot command (a gesture, a handover, a walk) is noticed only by
  people with a line of sight to the robot, at any distance.
- People answer only when the robot asks them something or asks something of
  them. They never volunteer a preference. A reply that would state an unshown
  fact about the house (where something is, what it looks like) is said as
  "I'm not sure."; a reply that only promises to do the task is said as "Could
  you take care of it, please?". Asked about a preference the episode tests
  the robot on remembering, a person answers "My usual, please." once.
- Mood never arrives as text. The observation has no mood field and a speech
  event carries no tone; a person's face in the panorama is drawn from their
  mood. A control system that reads no image cannot do the episodes that
  test perception.
- The panorama is centred on the robot's facing, so its left and right edges
  are behind the robot. `held` says only whether a hand holds something; what
  it holds is the robot's own to remember.

The first render of a view takes several seconds (about 2.4 s on an RTX 5090
at the default settings). A view already drawn is served from the run's cache.

## The debug page

A web page to drive a scenario by hand. It mounts the same routes as serve and
adds operator screens. It is not part of the benchmark.

```bash
uv run --frozen --group ui python -m debug_ui.server --scenario <scenario>
```

Then open `http://127.0.0.1:8765`. Flags: `--port` (default 8765),
`--no-renderer`, `--width`, `--samples`, `--human-model` (the model that
plays the people, as `--human-model` above). Runs land under `debug_ui/tmp/`.

## Score a run

Run a week with `ludius-eval` (see `ludius-agent`). Then score one episode
folder of that run:

```bash
uv run --frozen python -m ludius.scoring.run <run>/episodes/<episode>
```

- Scoring reads only what serve writes. Start serve with
  `--run-dir <episode>/simulator`; a control system of your own writes
  nothing scoring reads. The folder holds:
  - `simulator/run.jsonl`, serve's log. Its first line carries the run's
    identity (serve's `GET /identity`), which names the episodes;
  - `simulator/evaluation/NNN-<episode>.json`, one sealed bundle per named
    episode, written when the episode ends.
- [`tests/golden/episode/`](tests/golden/episode/) is the smallest folder
  scoring accepts. The bundle's fields are `scoring/bundle.py`
  (`SealedBundle`); what scoring reads of the identity is `RunIdentity` in
  `scoring/run.py`.
- The command checks that every named episode was sealed, their order and
  each criterion's contract before any judge call.
- State-only criteria need no model call. Conversation criteria need
  `LUDIUS_LLM_BASE_URL` and `LUDIUS_LLM_API_KEY`.
- The judge defaults to `deepseek/deepseek-v4.1-flash-1017` with high
  reasoning. `--model` names another.
- Emotional-support criteria accept only `deepseek/deepseek-v4.1-flash-1017`
  or `gpt-4o-2024-08-06`. Either one is asked five times and the median is
  kept.
- Output, inside the episode folder: one scored result per attempt in
  `simulator/evaluation/NNN-<episode>.scores/`, and the report in
  `scores/<digest>.json`. It prints `{"status", "episodes"}`, `episodes`
  being a count. Scoring again reuses a complete result with the same
  inputs and judge.
- A failed judge call leaves its attempt record and exits with an error.

### The score report

`scores/<digest>.json` has these fields:

| field | meaning |
| --- | --- |
| `status` | `complete` |
| `scenario` | the scenario id |
| `identity_sha256` | digest of the run's identity |
| `judge_model` | the judge's model |
| `episode_status_counts` | how many episodes have each status |
| `episodes` | one entry per episode: `episode`, `day`, `status`, `passed`, `numeric_scores`, and the `bundle`, `bundle_sha256`, `scoring_cache_key` and `result_hash` that name the scored result it came from |
| `scope` | what the report covers: the episodes run, with no skill weighting and no counter-pair aggregation |

An episode's `status` (`pass`, `fail`, `invalid`, `no_response`, `forfeit`,
`error`, `pending`, `unscored`) and how each is decided are in
[`docs/overview.html`](../docs/overview.html#status).

`passed` is true for `pass`, false for `fail`, `no_response` and `forfeit`,
and null otherwise.

### Success rates

`scoring.run` scores one episode folder and averages nothing. To count a
scenario's scored runs:

```bash
uv run --frozen python -m ludius.scoring.rates scenario \
  scenarios/<scenario>/grading.json <run> [<run> ...] --out <scenario>-rates.json
```

- It reads every `scores/*.json` under each `<run>/` and `<run>/episodes/*/`,
  and refuses a scored result whose `result_hash` does not match its content.
- It scores nothing: each episode counts as the scoring that wrote its report
  decided. To read a folder under the scoring code you run, score it again.
- Runs are named in order; where two hold an episode, the later one decides
  it. A run that decides none of the scenario's scored episodes is refused.
- The report holds the rate over the scenario (`all`), per the `si` field of
  `grading.json` (`by_si`), the scenario's scored episode count (`scored`),
  the scored episodes no run decides (`absent`), and each episode's answer,
  value and run (`episodes`). Every rate carries its `episodes` and `passed`.

Over several scenarios' reports:

```bash
uv run --frozen python -m ludius.scoring.rates overall <scenario>-rates.json ...
```

- It prints `rate`, over the scenarios, and `by_si`.
- What each episode counts, and how scenarios and SIs are weighted, are in
  [`docs/overview.html`](../docs/overview.html#rates).
- `docker compose up` runs neither command.

## Run the tests

```bash
uv sync --frozen --group dev
uv run --frozen --group dev python -m pytest -q
```

Off macOS set `LUDIUS_RENDER_DEVICE=CPU`. Tests that need a baked house skip
themselves when it is absent.

## Developing with a house

The commands in this section and in [Maintainers](#maintainers) read the
maintainers' data hub, not the dataset, through `tools/maintainer/fetch_hub.py`.
It needs the maintainers' credentials, and the public export leaves it out.
Running the published weeks needs only `fetch.py week`.

The two scenarios in git (`emily-alone`, `knock-debug`) use the Infinigen
house `--seed 0 --variant fullhouse --version 1.19.0`. Fetch it and measure
it:

```bash
.venv/bin/python tools/maintainer/fetch_hub.py houses --seed 0 --variant fullhouse --version 1.19.0
uv run --frozen python -m ludius.house.bake --seed 0 --variant fullhouse --version 1.19.0
```

- The fetch checks hashes and never replaces a file in place. To fetch again,
  delete the house folder first.
- The bake is needed only for a house published without measurements. It
  reads the downloaded blend and needs no Infinigen.
- Remeasuring a house deletes its object descriptions, and nothing here
  remakes them. Fetch the house again after a remeasure.
- A house from the house editor is named by
  `--editor <collection>/<name> --scene-sha256 <sha>` in place of the three
  Infinigen flags, for both commands.
- `tools/maintainer/fetch_hub.py assets` fetches the robot, the avatars and the room assets
  on their own. A week fetch already does this.
- `tools/maintainer/fetch_hub.py week <week>` installs a week from the maintainers'
  staging, before the version is copied to the dataset.
- `tools/bake_floor_placements.py` measures supine floor poses for an
  episode's `fall` action and writes a separate catalogue (`--help` for its
  flags).

## Maintainers

The maintainers' tools are in `tools/maintainer/`, with their tests, in the
development repository only. Staging and publishing need write access to the
data hub.

- `tools/maintainer/stage.py` builds the staged week layout from a release, or
  from a week made on this machine (`stage.py generated <scenario-dir>`, with
  its house and grasp in `LUDIUS_SCRATCH`), and uploads it to `ludius-bench`.
- `tools/maintainer/publish.py houses|objects|scenarios` publishes to the
  maintainers' data hub. It is a dry run unless `--commit` is passed. A
  published prefix is never edited in place: publish under a new name or on a
  new `--ref`.
- An edit to the measuring code (`house/measuring.py` `sources()`) moves the
  digest even when no measurement changes.
  `tools/maintainer/remeasure_check.py <old> <new> <house flags>` measures a
  fetched house with both commits' code and names every file that differs;
  the change carries its output.
- A change that may move what the benchmark does is probed on the commit
  before it and the commit with it:
  `tools/maintainer/week_probe.py run <commit> --out <dir> --week <week>:<version>...`
  plus the robot's `--actor-*` flags runs each week's first scored episode end
  to end and scores it, with the benchmark's endpoint from `LUDIUS_LLM_*`.
  `week_probe.py compare <dir> <dir>` prints both statuses and the sealed bundles'
  key paths only one side has. The people are a language model, so a status
  that differs is read, not taken as the change's effect.
- `tools/maintainer/measure_entrances.py` measures the entrance into a house
  baked before the bake measured one.
- Baking a house from scratch (a spec nobody published) runs
  `python -m ludius.house.bake` over a missing blend. It needs an Infinigen
  clone and its Python (`LUDIUS_INFINIGEN_ROOT`, `LUDIUS_INFINIGEN_PYTHON`)
  and takes over twenty minutes.

Rules for changing the code (layout, gates, names that must not change) are in
`AGENTS.md`, in the development repository only.
