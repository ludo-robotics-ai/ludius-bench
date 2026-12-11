# ludius-gen: the week generator

> [!NOTE]
> The scenario generator is provided for research transparency. Generating new
> weeks currently requires additional assets and internal preparation tools
> that are not included in this release. This does not affect evaluation on
> the six published benchmark editions.

Writes one week of LUDIUS scenarios with an LLM and checks it against the
benchmark's own loader. The package is `ludius_gen`.

- Input: a seed, a baked house, and the block catalogue
  (`src/ludius_gen/knowledge/blocks.yaml`: blocks 01 to 15, their cases and
  rubrics).
- Output: a scenario directory the benchmark (`../ludius`) loads unchanged,
  plus operator-only sidecars.
- It imports the benchmark through one editable path dependency
  (`ludius = { path = "../ludius", editable = true }` in `pyproject.toml`).
  The benchmark never imports it.

## Install

Python 3.13, [uv](https://docs.astral.sh/uv/), and what `../ludius` needs
(a C compiler, and on Linux Blender's libraries; see its README). Each
package has its own environment:

```bash
cd ../ludius && uv venv --python 3.13 && uv sync --frozen --group dev
cd ../ludius-gen && uv sync --frozen --group dev
```

## Before a run

Generation reads the house and the objects from disk. It never fetches or
bakes. These commands run in `../ludius` and read the maintainers' data hub,
not `ludius-bench`, so they need the maintainers' access (see
`../ludius/README.md`):

```bash
.venv/bin/python tools/maintainer/fetch_hub.py objects     # object meshes and the grasp bake, into the scratch
.venv/bin/python tools/maintainer/fetch_hub.py houses --seed 0 --variant twobed-interaction-v2 --version 1.19.0
.venv/bin/python -m ludius.house.bake   --seed 0 --variant twobed-interaction-v2 --version 1.19.0
```

- The scratch is `~/work/ludius/`, or `LUDIUS_SCRATCH`. Use the same value
  when you generate.
- Without `--house`, the generator picks from every baked
  `twobed-interaction-v2` house with Infinigen seed 0 to 7, by
  `seed % pool size`. One baked house is enough.
- Any other house is named with `--house` (below) and is fetched and baked
  with the same flags.
- A house is refused before any LLM call when it lacks a measured entrance,
  a door leaf with verified open and closed positions in every room, or a
  reachable pick/place surface in every room but the entrance.
- A house with no measured entrance is reported to the maintainers, who
  measure the entrance in place. Remeasuring it in `../ludius`
  (`python -m ludius.house.bake <flags> --remeasure`) measures the entrance
  too, but deletes the house's object descriptions, and nothing here remakes
  them.

## LLM endpoints

Two clients, both configured by environment:

| Client | Writes | Environment | Default model |
|---|---|---|---|
| `--backend openai` | story plan, scenes, review | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` | `gpt-4o` (`--model`) |
| `--backend anthropic` | the same | `ANTHROPIC_API_KEY` | `claude-sonnet-5` (`--model`) |
| structured author | user models, evaluation | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` | `gpt-6-astra` (`--author-model`) |

- The structured author always runs, so `OPENAI_API_KEY` is required with
  either backend.
- The structured author posts to `$OPENAI_BASE_URL/responses` (default
  `https://api.openai.com/v1`). The endpoint must serve the OpenAI Responses
  API with strict JSON-schema output.
- The `openai` backend calls Chat Completions with `response_format: json_object`.
- The benchmark's own `LUDIUS_LLM_*` variables are not read here.

## Generate a week

From this directory:

```bash
export OPENAI_API_KEY=...
uv run python -m ludius_gen \
    --seed 1 --name my-week --backend openai \
    --per-block 5 --retries 2 --author-model gpt-5.5 --author-reasoning high \
    --records scratch/my-week.records
```

In a named house instead of the pool:

```bash
uv run python -m ludius_gen --seed 1 --name my-week \
    --house "--editor COLLECTION/NAME --scene-sha256 SHA"
```

Flags (`src/ludius_gen/cli.py`):

| Flag | Default | Meaning |
|---|---|---|
| `--seed` | `0` | Cast, calendar and pool house |
| `--name` | `scope-week` | Scenario id and directory name |
| `--house` | pool by seed | House flags as `ludius.house.bake` takes them, in one quoted string |
| `--backend` | `openai` | `openai` or `anthropic` |
| `--model` | backend default | Model for plan, scenes and review |
| `--per-block` | `5` | Minimum episodes per block |
| `--retries` | `2` | Repair rounds for the plan and for each block |
| `--records DIR` | none | Keep every backend call in `DIR`; a repeated request is answered from it |
| `--out-root` | `../ludius/scenarios/` | Where the scenario is written |
| `--author-model` | `gpt-6-astra` | Model for user models and evaluation |
| `--author-reasoning` | `max` | `low`, `medium`, `high`, `xhigh` or `max` |
| `--author-max-output-tokens` | `24000` | Output cap per authoring request |
| `--floor-assets DIR` | off | Use the house's measured floor placements; `DIR` is the avatar asset root their digests are checked against |

The command prints the validation report, the blocks covered, the episode
count, and any block under the `--per-block` target. It exits 1 when
validation fails.

## What it writes

Under the output root (default `../ludius/scenarios/`):

| Path | Content |
|---|---|
| `<name>/scenario.yaml` | The week: house, cast, schedule |
| `<name>/people/*.yaml` | One file per person |
| `<name>/episodes/*.yaml` | Setup, user models and `evaluation` per episode; the benchmark scores from these |
| `<name>/grading.json` | Operator-only intent and unexecuted reference trajectories |
| `<name>/key.json` | Operator-only hidden key: cast, household, room use, house layout |
| `<name>/story.json` | Operator-only story plan and reviewer verdicts |
| `<name>/staging.json` | Operator-only object staging intent and resolved sequence |
| `<name>/authoring.json` | Operator-only authoring plans, bindings and calls |
| `<name>.preparation.json` | The seed, the backend and model, the budgets, and the house view the prompts saw |
| `<name>.authoring-cache/` | Every structured-author request and response, by digest |

- An existing `<name>/` is never overwritten. The directory appears only
  after `Scenario.load` and `validate_places` pass on it.
- The sidecars are not part of the robot's observation.
- The written scenario runs like any other in `../ludius/scenarios/` (see
  `../ludius/README.md`).

## Stages

| Stage | Decides | Code |
|---|---|---|
| key | Two residents and a visitor, relationships, ages, occupations, preferences, a seven-day calendar, household agreements, the house | `key/` |
| week | A story plan, then each block's scenes, repaired on validator errors, then each episode's day and window | `week/` |
| answers | A reference trajectory per scored episode | `answers/` |
| runtime | The scenario, person and episode documents: real anchors for people, things and the robot; user models; evaluation | `runtime/` |
| emit | The documents written to a staging directory, gated by the loader and placement, then published | `emit/` |

`_pipeline.py` runs the stages in this order. A stage imports the stages above
it and the shared modules, never a stage below it: `check/` (block rules and
counter pairs, run by the week's repairs and by the final gate), `knowledge/`,
`llm/`, `schema.py`, `initial_reactions.py`, `materials.py`, `assets.py`,
`prompt_resources.py`, `_errors.py`. A shared module imports no stage.
`tests/test_dependency_rules.py` holds that order, imports at module top, and
no import cycle.

### Key

- Nationality and name background are sampled independently from explicit lists.
- Gender is female, male or nonbinary. A family may include a child aged eight
  or older; partner and roommate pairs are adults.
- Avatars are adult assets: exact age is not shown, and the key records that.
- The calendar covers onsite, remote, hybrid, night and weekend work, free time
  and sleep. Episodes are scheduled around it, memory producers before
  consumers. No feasible slot is an error.
- Personas are never in the robot's observation. The robot learns them through
  episodes.

### Scenes

- The model writes the week block by block from the catalogue, the key and the
  house's vocabulary (commands, moods, gestures, postures and room states,
  rendered from `ludius.materials`).
- The story plan and each block get `--retries` repair rounds on the
  validator's errors.
- Missing targets, impossible rooms or surfaces, unsupported cues, unknown
  preferences and unplanted memory requirements fail. The normalizer fixes
  spelling; it does not invent objects, move a scene or drop a memory link.
- Code, not the model, chooses furniture and surface anchors and checks the
  pickup, place and handover sequence.
- Props are episode state, taken from
  `../ludius/catalogues/manipulatable_assets.json` and joined to the fetched
  object meshes. A kind without a mesh is reported, never substituted.

### User models and evaluation

- The structured author writes each episode's character reactions and its
  evaluation once the scenes validate. The scene review is recorded with the
  scenario and does not gate this step.
- Its system prompts start with the two guides,
  `src/ludius_gen/knowledge/user-model-authoring.md` and
  `src/ludius_gen/knowledge/evaluation-authoring.md`: an explicit input to
  every request, so editing them changes every request.
- One attempt plus at most two content repairs per request. Refusals,
  incomplete output, token exhaustion and HTTP errors are errors, not repairs.
- `runtime/review_rules.py` holds the rules code can apply, for example:
  - grading may not name a catalogue example person or thing the episode lacks;
  - an SI13 or SI14 correction opens with a short line;
  - nobody stands in a doorway the setup did not choose;
  - an SI13 wanted thing is not the nearest pick;
  - every present character can answer the robot.
- A source episode may name a `doorbell_ringer`: a cast member out of the house
  at that hour, whose opening reaction rings the doorbell.

### Reference trajectories

- Each `grading.json` row has a `gt_trajectory` (`steps`, `branches`,
  `terminal`, `pair`, `limitations`), marked `execution_status: not_executed`.
- These are illustrative paths, not replays or exact-string answers. Scoring
  uses the episode's `evaluation`.

## Tests

```bash
uv run --frozen --group dev python -m pytest -q
```

The suite needs no house, no network and no key. `tests/fixtures/seed0/` is a
recorded run of `--seed 0` in the pool's seed-0 house:

- `preparation.json`: the seed, the model, the house, its layout and the house view.
- `llm/`: every backend reply, keyed by the digest of its request.
- `materials/` and `seed_schema/`: the vocabulary and output schema those
  requests used, checked against their digests.

`tests/seed0.py` replays the week stage from these. A changed prompt or
catalogue changes the request digest, and the replay fails until the run is
recorded again. To record it again, with `MODEL` the model named in
`preparation.json` and `OPENAI_BASE_URL` an endpoint that serves it:

```bash
rm -rf tests/fixtures/seed0/llm
uv run python -m ludius_gen --seed 0 --name seed0 \
    --out-root scratch/seed0-run --model "$MODEL" --author-model "$MODEL" \
    --author-reasoning high --per-block 5 --retries 9 --records tests/fixtures/seed0/llm
cp scratch/seed0-run/seed0.preparation.json tests/fixtures/seed0/preparation.json
```

Replace the `materials/` and `seed_schema/` snapshots and their digests from
the same run. Do not relabel old responses as replies to new requests.

## Where it stops

- It does not fetch, bake or measure houses, and does not fetch objects.
- It does not run, score or publish episodes. The benchmark in `../ludius`
  does that.
- Validation proves structure and placement. It does not prove an episode is
  solvable or that its social answer is right: reference trajectories are not
  executed. A person reviews each week beside the rendered scenes.
- Houses come from the `twobed-interaction-v2` pool or `--house`; variety is
  limited to what is baked.
- No-action termination has no rule. References mark it unresolved and never
  claim a pass.
