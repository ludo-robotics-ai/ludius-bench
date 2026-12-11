# ludius-agent

An example control system for the [ludius benchmark](../ludius/README.md), and
the runner that evaluates a model through it. The command is `ludius-eval`.

ludius serves a simulated week in a house over HTTP: read an observation, read
events, issue a command, advance to the next event. It names no tool and keeps
no memory. This package is one robot built on that surface:

- tools for the served commands, plus `memory_fetch`;
- a model loop that is called at each event and lets time advance only while it
  is idle;
- the robot's memory of the week's earlier scenes, written before each episode
  and searched during it;
- a runner that starts or attaches to serve, runs the episodes, and keeps its
  own record beside the folder serve writes for scoring.

**A participant may replace this whole package** with their own control
system. Anything that speaks serve's HTTP surface works (routes, bodies and
status codes in [`../ludius/README.md`](../ludius/README.md#http-routes); this
package reads them in [`src/ludius_agent/environment/wire.py`](src/ludius_agent/environment/wire.py)).
Scoring reads only what serve recorded under the episode's `simulator/`.

## Where it stops

- It does not simulate, render or score. ludius does all three.
- It never imports `ludius`. It reaches serve over HTTP only;
  `tests/test_boundaries.py` checks this.
- It does no perception. Serve names the speaker of every speech event and the
  person in every face box.
- It does not install weeks or prepare the ludius checkout.
- It does not resume. A failed or interrupted run is rerun in a new run folder.
- It never shows serve's `/log` or `/identity` to the model. Those carry ground
  truth and are only archived.

## Install

Python 3.13 and [uv](https://docs.astral.sh/uv/). From this directory:

```bash
uv sync --frozen
uv run --frozen ludius-eval --help
```

Or as an image: `docker build -t ludius-agent .`

Memory, which is on by default:

- Before each episode the runner reads serve's `/history` and mem0 writes
  the robot's memory of those scenes. That takes model calls on the
  `memory` role (see [The robot's models](#the-robots-models)): up to two
  per earlier scene, fewer when the run's memory cache already holds a
  shared past.
- Memories are embedded on the CPU with the fastembed model
  `BAAI/bge-small-en-v1.5`. The Docker image holds it (`FASTEMBED_CACHE_PATH`
  is `/opt/fastembed` there). In a checkout fastembed downloads it on first
  use, which needs network once, or a cache filled beforehand (fastembed reads
  `FASTEMBED_CACHE_PATH`; by default `fastembed_cache` in the system temp
  folder).
- `--no-memory` turns all of this off.

## Run one episode with Docker

The repository root's `compose.yaml` runs one episode end to end: fetch the
week, start serve, run this package against it, score. Settings are in the
root `.env.example`. See the root README.

## Run with a ludius checkout (`--ludius-root`)

`ludius-eval` starts one serve process per episode from a ludius checkout, by
default `../ludius` relative to the working directory.

1. Prepare the checkout as [its README](../ludius/README.md) says. A staged week
   is one command, run from `ludius/`:

   ```bash
   LUDIUS_SCRATCH=~/work/ludius/<week> .venv/bin/python tools/fetch.py week <week> --version <version>
   ```

2. Set the benchmark's own endpoint (the people, the matcher) and the same
   scratch. Serve inherits them.

   ```bash
   export LUDIUS_LLM_BASE_URL=...
   export LUDIUS_LLM_API_KEY=...
   export LUDIUS_LLM_MODEL_PREFIX=...   # optional: a prefix the endpoint's model names need
   export LUDIUS_SCRATCH=~/work/ludius/<week>
   ```

3. Run the week, from this directory:

   ```bash
   uv run --frozen ludius-eval --scenario <scenario> --run runs/<new-name> \
     --actor-model <model> --actor-base-url <url> \
     --actor-provider openai_responses --actor-key-env MY_ACTOR_KEY
   ```

The runner lists the week (`python -m serve --scenario <scenario>
--list-episodes` in the checkout) and runs every episode in order, each with a
fresh serve and a fresh model loop. `--episodes a,b` runs only those week
entries.

Checked before the first boot:

- `uv` is needed: serve starts as `uv run --frozen --group ui python -m serve`
  in the checkout, and a missing `uv` fails when the week is listed.
- `LUDIUS_LLM_BASE_URL` and `LUDIUS_LLM_API_KEY` are set and non-empty.
- `--run` does not exist yet.
- The scenario exists under `scenarios/<name>/` of the checkout.

Serve answers `/history` from the scenario's `grading.json`; a scenario without
it fails to boot unless the run uses `--no-memory`. A boot that fails leaves
its reason in the episode's `serve.log`.

Episodes are independent. Serve gives each episode the same past, as if the
robot had acted rightly in it, so a wrong episode does not change what later
episodes remember.

## Run against a serve started elsewhere (`--serve-url`)

```bash
ludius-eval --serve-url http://serve:8770 --scenario <scenario> --run /runs/<run> \
  --actor-model <model> --actor-base-url <url>
```

This is how the root `compose.yaml` runs it. The runner:

- checks that serve runs `--scenario`, and runs the one episode serve was
  started with;
- writes into `<run>/episodes/<episode>/`, where serve writes `simulator/`
  (start serve with `--run-dir <run>/episodes/<episode>/simulator`, and with
  `--history` unless the run uses `--no-memory`);
- ends serve with `POST /finish`;
- records the URL in provenance in place of the ludius source hash.

The benchmark's endpoint and the people's model are serve's settings here, so
`LUDIUS_LLM_*` are not needed and `--human-model` must stay at its default.

## The robot's models

There is no default model or endpoint. These are the participant's choice.

| Flag | Meaning |
|---|---|
| `--actor-model` | Model name. Required. |
| `--actor-base-url` | Endpoint. Required. |
| `--actor-provider` | The API the endpoint speaks. `chat_completions` for vLLM, SGLang or any `/v1/chat/completions` server (`/chat/completions` is appended to the base URL). `openai_responses` (default) for the OpenAI Responses API. `anthropic` for the Anthropic Messages API. |
| `--actor-key-env` | Name of the environment variable holding the key. Without it no key is sent, which a local server accepts. A named variable that is unset or empty stops the run. |
| `--actor-context` | Context window, default 100000. |
| `--actor-max-tokens` | Output limit, default 8000. |
| `--actor-reasoning` | Reasoning effort, default `low`. `chat_completions` does not send it: the served template thinks on every turn. |

Two more roles run on the robot's side:

- `aux` compacts the context when it fills.
- `memory` writes the robot's memory of the earlier scenes before each episode.

Each takes `--aux-*` or `--memory-*` flags with the same names. A role without
its own flag takes the actor's model, endpoint, provider and key. A role with
its own `--*-base-url` sends only its own `--*-key-env`, never the actor's.
Defaults: context 100000, output 8000, reasoning `low` (`medium` for memory).
The actor runs with tool choice `auto` and parallel calls; aux and memory run
with tool choice `none`. SDK retries are off. Keep aux and memory fixed when
comparing actors.

`--human-model` names the model serve has play the people, on the benchmark's
endpoint. Default `z-ai/glm-5.3-flash`.

## Other options

| Flag | Default | Effect |
|---|---|---|
| `--episodes a,b` | whole week | Week entries to run. A name outside the week fails before the run folder is made. |
| `--memory-cache DIR` | `<run>/memory` | Where the memory store after each past is kept. A rerun of failed episodes names the first run's `<run>/memory` so it writes on from the same memory. |
| `--no-memory` | off | Test feature. Serve runs without `--history`, no memory is written, `memory_fetch` is not offered. |
| `--render-width` | 1920 | Panorama width in pixels (positive, even), passed to serve as `--width`. |
| `--no-face-boxes` | off | Frames are not drawn on; the people in view are still named in text. |
| `--no-renderer` | off | Test feature. No images and no people line. |
| `--same-instant-limit` | 64 | Policy calls allowed at one unchanged world instant, per episode. Past it, the runner forfeits the episode (serve's `POST /forfeit`). |
| `--total-policy-limit` | 300 | Policy calls allowed per episode. Past it, the runner forfeits the episode. |
| `--operation-timeout` | 600 | Wall seconds per model operation. |
| `--http-timeout` | 600 | Wall seconds per serve request. |
| `--ready-timeout` | 600 | Wall seconds for serve to boot or list the week. |

Past a policy-call limit the episode is forfeited and scores `forfeit`; past a
wall-time limit it fails. Neither advances time to escape.

Three ablation switches each turn one part of this control system off. They
combine freely.

| Switch | What the model gets instead |
|---|---|
| `--history-in-prompt` | The week's earlier scenes, whole, at the end of the system message. No memory is written and `memory_fetch` is not offered. |
| `--tools served` | One tool per served command, under the benchmark's own name, description and schema. Arguments go out unchecked; answers are the served JSON. |
| `--plain-context` | A one-sentence system message before the environment context, the newest 30 frames as JPEG, no compaction, no face boxes. An episode that outgrows the model's context fails. |

## What the model sees

- Tools: `say`, `search`, `moveto`, `turnto`, `pickup`, `place`, `put_inside`,
  `handover`, `receive`, `knock`, `room_device` (the room commands), `gesture` (the gesture
  commands), `stop`, and `memory_fetch` when memory is written. Their
  descriptions are in `src/ludius_agent/environment/robot_tools.py`.
- A command runs in the background. Its start answers with the served command
  ID (`c3`); its completion arrives later as an event, such as
  `c3 (say): success`.
- Each observation is a JSON state (`room`, `holding`, `busy`, `running`,
  `time`), the panorama, and a line naming the people in view. By default
  a request carries only the newest panorama; every older one reads `[image
  omitted]` (`--plain-context` keeps the newest 30).
  The journal under `harness/` keeps them all, so it holds more frames than
  the model saw.
- Events read as lines: `<Speaker>: <text>` (with `[the rest was out of
  earshot]` when the robot heard only part), `You hear the doorbell ring.`,
  `You see someone fall.`.
- The system message (`context.SYSTEM`) carries the house's rooms and the
  household's rules from serve's `/environment`. It carries nothing else a
  scenario wrote.
- `memory_fetch {"query"}` returns ten memories with `text`, `learned_on` and
  optionally `updated_on`. It takes no world time.

## Your own tools (`--tools`)

`--tools` picks how served commands become the model's tools: `default` (the
tools above), `served` (the ablation above) or a path to a `.py` file. The file
defines a module-level `TOOLSET`, an instance of a subclass of
`ludius_agent.environment.toolset.Toolset`:

| Member | Returns |
|---|---|
| `quiet` | The tool names whose successful start does not wake the model. |
| `declare(schemas, memory)` | The `ToolDecl`s offered, in prompt order, from `/commands` (command name to JSON schema). With `memory`, include `robot_tools.MEMORY_FETCH` once; without, leave it out. Raise when the served commands are not what the tools were written for. |
| `translate(call, running)` | `(command, arguments)` to issue, or a refusal reason. `running` maps each running command ID to the tool it was called as. |
| `accepted(call, command_id, running)` | The call's answer once serve accepted the command. |
| `finished(event, call)` | `(text, wakes)`: what the model reads when the command ends, and whether that wakes it. |

[`examples/talk_and_walk.py`](examples/talk_and_walk.py) offers only `say`
and a `walk` that issues `moveto`:

```bash
uv run --frozen ludius-eval --scenario <scenario> --run runs/<new-name> \
  --actor-model <model> --actor-base-url <url> --tools examples/talk_and_walk.py
```

The run loads the file once, before the first episode, and one object serves
every episode. The environment keeps the rest: it refuses unknown tools and
reused call IDs, answers `memory_fetch` (a toolset that places it wrongly fails
the episode), issues the command and delivers its completion. Provenance records
the file's absolute path, the sha256 of the bytes that ran and the quiet tools.

## The run folder

```
<run>/
  status.json                  run state and one state per episode
  memory/<digest>/             memory store after each past (unless --memory-cache)
  episodes/<episode>/
    status.json                state, complete, failures, policy_calls
    provenance.json            models, prompts, tools, switches, source hashes, ludius source hash or serve URL
    serve.log                  serve's output (only when the runner started serve)
    simulator/                 written by serve, all that scoring reads: its log and evaluation/
    benchmark/run.jsonl        serve's /log, archived byte for byte
    benchmark/identity.json    serve's /identity
    harness/                   session-0000.jsonl journal, session-0000/ image and
                               model-exchange files, run.json
    memory/writes.jsonl        each scene written into memory
    memory/remembered.json     the memories and the settings that wrote them
```

States are `pending`, `running`, `complete`, `failed` or `interrupted`. A
failed episode is recorded and the week goes on; the run then ends `failed`.
An interruption stops the week; later episodes stay `pending`. Failure records
hold exception class names only, never provider text or keys.

`ludius-eval` exits 0 when every episode completed, 130 on interruption, and 2
otherwise, printing `evaluation stopped: <exception names>` to stderr.

## Scoring

Scoring is ludius's. It runs per episode folder, from the ludius checkout:

```bash
uv run --frozen python -m ludius.scoring.run <run>/episodes/<episode>
```

It reads only `simulator/`, which serve writes: the log's first line (the
run's identity) and `simulator/evaluation/*.json`, and writes `scores/`.
Nothing this package or the model wrote is read. The ludius README names the
judge model, the folder's contract and [the report's
fields](../ludius/README.md#the-score-report).

## Developing

Module ownership and code rules: `AGENTS.md`, in the development repository
only. The big picture: [`docs/overview.html`](../docs/overview.html).

Gates, from this directory, as the development repository's CI runs them
(on Debian trixie with `git`, `libxcb1`, `libgl1` and `libglib2.0-0t64`
installed):

```bash
uv lock --check
uvx ruff@0.15.21 check .
uvx ruff@0.15.21 format --check .
uv run --frozen --group dev python -m pytest -q
```

Tests marked `integration` boot a real serve and need a prepared ludius
checkout: `uv run --frozen --group dev python -m pytest -q -m integration`.
