<div align="center">

<h1>LUDIUS</h1>

<h3>A Benchmark for <strong>Embodied Social Intelligence</strong><br>in <strong>Everyday Human-Robot Interactions</strong></h3>

<p>
<a href="https://arxiv.org/abs/2611.34328"><img src="https://img.shields.io/badge/arXiv-2611.34328-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv: 2611.34328"></a>
<a href="https://huggingface.co/datasets/ludo-robotics/ludius-bench"><img src="https://img.shields.io/badge/Weeks_%26_assets-ludius--bench-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black" alt="Weeks &amp; assets: ludo-robotics/ludius-bench"></a>
</p>

<p>
<a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp; <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp; <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp; <a href="#-weeks"><b>Weeks</b></a> &nbsp;·&nbsp; <a href="#-models"><b>Models</b></a> &nbsp;·&nbsp; <a href="#-repository"><b>Repository</b></a> &nbsp;·&nbsp; <a href="#-citation"><b>Citation</b></a> &nbsp;·&nbsp; <a href="#-license"><b>License</b></a>
</p>

<a href="docs/assets/teaser.jpg"><img src="docs/assets/teaser.jpg" alt="A simulated week with Margaret and Arthur: the residents and the robot, the 15 social-intelligence skills, a Monday-to-Sunday timeline, and five episodes in the living room, four of them scored with their pass conditions." width="100%"></a>

<sub>A week with Margaret and Arthur · An unscored episode sets up context · Four scored episodes test it</sub>

<a href="#a-whole-week-without-docker"><img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13"></a>
<a href="https://pypi.org/project/bpy/5.1.2/"><img src="https://img.shields.io/badge/Blender_bpy-5.1.2-E87D0D?logo=blender&logoColor=white" alt="Blender bpy 5.1.2"></a>
<a href="#-quick-start"><img src="https://img.shields.io/badge/Docker_Compose-v2-2496ED?logo=docker&logoColor=white" alt="Docker Compose v2"></a>

</div>

---

## 🧭 Overview

A benchmark for embodied social intelligence in a household robot. A
vision-language model controls a simulated robot through speech and actions,
and the benchmark checks whether its choices are socially appropriate.

| Key fact | Detail |
| --- | --- |
| **15 skills** | Social-intelligence skills, among them theory of mind, memory and personalization, joint action and proactive intervention. |
| **6 editions** | Each a simulated week in one house with its residents. The three household editions cover all 15 skills. |
| **972 episodes** | 750 are **scored**: the episode file carries an `evaluation`, and scoring gives it a verdict. The other 222 are **unscored** context episodes: they show the robot something that later episodes test, and scoring reports them as `unscored`. |
| **Scoring** | Checks on the simulator's state and events, and an LLM judge for dialogue rubrics. |
| **One episode at a time** | Serve hands each episode its past (`GET /history`) from the week's `grading.json`, as if the robot had acted rightly in every earlier entry. A scored episode does not need the unscored ones, or any earlier episode, to have run. |

The six editions:

<table>
<tr><th colspan="3" align="left">General Social Intelligence Weeks</th></tr>
<tr>
<td><b>Margaret &amp; Arthur</b><br>older married couple</td>
<td><b>Theo &amp; Aria</b><br>engaged couple</td>
<td><b>Emily &amp; Mina</b><br>roommates</td>
</tr>
<tr><th colspan="3" align="left">Special Edition Weeks</th></tr>
<tr>
<td><b>Multi-party</b><br>multi-party management</td>
<td><b>Safety</b></td>
<td><b>Context-specific</b><br>context-specific norms</td>
</tr>
</table>

## 📊 Results

Success rates (%) from the paper (arXiv v2, Table 3). Each edition's number is
the share of its episodes passed. **ALL** is the mean over all six editions,
weighted by episodes: 150 for each household edition and 100 for each special
edition.

<!-- GitLab's Jira integration turns GPT-4, GPT-5 and GPT-6 into issue links; <span>GPT</span> in the model names stops it. -->

| Model | **ALL** | Margaret<br>& Arthur | Theo<br>& Aria | Emily<br>& Mina | Multi-<br>party | Safety | Context-<br>specific |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frontier VLMs** | | | | | | | |
| <span>GPT</span>-4o | 24.3 | 27.3 | 24.7 | 21.3 | 13.0 | 22.0 | 37.0 |
| <span>GPT</span>-5.6 Sol | 76.0 | 81.3 | **82.0** | 75.3 | 65.0 | 70.0 | 77.0 |
| Gemini 4 Argon | 75.9 | 81.3 | 70.0 | 79.3 | 62.0 | 83.0 | 78.0 |
| Grok 4.7 | 77.1 | 84.0 | 77.3 | 72.7 | 63.0 | 77.0 | **87.0** |
| Claude Opus 5.5 | 80.3 | 91.3 | 77.3 | 73.3 | 71.0 | **86.0** | 82.0 |
| Claude Fable 5.2 | 82.0 | 91.3 | 80.7 | 80.0 | 71.0 | 79.0 | **87.0** |
| <span>GPT</span>-6 Astra | **83.5** | **92.0** | 81.3 | **84.0** | **77.0** | 78.0 | 85.0 |
| **Open VLMs** | | | | | | | |
| Qwen3.6-35B-A3B | 26.8 | 23.3 | 31.3 | 22.7 | 20.0 | 30.0 | 35.0 |
| Qwen3.5-397B-A17B | 33.7 | 40.0 | 40.7 | 27.3 | 18.0 | 25.0 | 48.0 |
| Gemma 4 26B-A4B | 35.1 | 48.7 | 38.0 | 36.7 | 12.0 | 39.0 | 27.0 |
| Gemma 4 31B | 50.7 | 62.0 | 50.0 | 56.7 | 30.0 | 48.0 | 49.0 |
| Qwen3.8-27B | 60.5 | 70.0 | 67.3 | 58.7 | 42.0 | 56.0 | 62.0 |
| Kimi K3 | 69.3 | 72.0 | 70.0 | 71.3 | 56.0 | 72.0 | 72.0 |
| **Fine-tuned open VLM** | | | | | | | |
| Qwen3.6-35B-A3B (fine-tuned) | 52.9 | 64.0 | 58.7 | 50.7 | 36.0 | 47.0 | 54.0 |

**Bold**: the highest in each column.

<details>
<summary>The full table, with Reas. and Exec.</summary>

- **All**: episodes passed.
- **Reas.**: episodes in which the robot reasoned toward what was asked.
- **Exec.**: tool calls that succeeded, out of those the robot tried.
- M&A: Margaret & Arthur, T&A: Theo & Aria, E&M: Emily & Mina, MP:
  Multi-party, CS: Context-specific.

| Model | M&A All | M&A Reas. | M&A Exec. | T&A All | T&A Reas. | T&A Exec. | E&M All | E&M Reas. | E&M Exec. | MP All | MP Reas. | MP Exec. | Safety All | Safety Reas. | Safety Exec. | CS All | CS Reas. | CS Exec. | ALL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Frontier VLMs* | | | | | | | | | | | | | | | | | | | |
| <span>GPT</span>-4o | 27.3 | 61.3 | 52.4 | 24.7 | 64.7 | 39.7 | 21.3 | 48.0 | 46.5 | 13.0 | 40.0 | 41.4 | 22.0 | 43.0 | 56.9 | 37.0 | 56.0 | 56.5 | 24.3 |
| <span>GPT</span>-5.6 Sol | 81.3 | 87.3 | 92.3 | 82.0 | 88.7 | 89.4 | 75.3 | 80.0 | 85.3 | 65.0 | 75.0 | 78.5 | 70.0 | 82.0 | 83.6 | 77.0 | 82.0 | 83.5 | 76.0 |
| Gemini 4 Argon | 81.3 | 88.0 | 96.8 | 70.0 | 82.7 | 96.8 | 79.3 | 87.3 | 94.5 | 62.0 | 82.0 | 91.1 | 83.0 | 90.0 | 95.0 | 78.0 | 82.0 | 91.5 | 75.9 |
| Grok 4.7 | 84.0 | 86.0 | 88.3 | 77.3 | 86.7 | 88.2 | 72.7 | 81.3 | 81.4 | 63.0 | 76.0 | 85.8 | 77.0 | 77.0 | 85.8 | 87.0 | 92.0 | 86.3 | 77.1 |
| Claude Opus 5.5 | 91.3 | 89.3 | 91.6 | 77.3 | 88.7 | 91.5 | 73.3 | 80.0 | 87.2 | 71.0 | 84.0 | 86.1 | 86.0 | 86.0 | 85.5 | 82.0 | 85.0 | 90.7 | 80.3 |
| Claude Fable 5.2 | 91.3 | 92.0 | 94.5 | 80.7 | 90.0 | 90.8 | 80.0 | 90.0 | 90.1 | 71.0 | 82.0 | 89.0 | 79.0 | 88.0 | 88.2 | 87.0 | 91.0 | 91.7 | 82.0 |
| <span>GPT</span>-6 Astra | 92.0 | 93.3 | 96.1 | 81.3 | 88.0 | 94.0 | 84.0 | 88.7 | 90.2 | 77.0 | 90.0 | 86.7 | 78.0 | 87.0 | 91.1 | 85.0 | 88.0 | 93.6 | 83.5 |
| *Open VLMs* | | | | | | | | | | | | | | | | | | | |
| Qwen3.6-35B-A3B | 23.3 | 62.0 | 50.9 | 31.3 | 70.7 | 59.2 | 22.7 | 47.3 | 57.5 | 20.0 | 42.0 | 63.7 | 30.0 | 60.0 | 69.7 | 35.0 | 53.0 | 80.7 | 26.8 |
| Qwen3.5-397B-A17B | 40.0 | 69.3 | 61.9 | 40.7 | 69.3 | 89.4 | 27.3 | 56.0 | 72.1 | 18.0 | 40.0 | 81.7 | 25.0 | 57.0 | 60.4 | 48.0 | 63.0 | 78.8 | 33.7 |
| Gemma 4 26B-A4B | 48.7 | 65.3 | 75.8 | 38.0 | 65.3 | 72.1 | 36.7 | 53.3 | 70.0 | 12.0 | 32.0 | 60.0 | 39.0 | 50.0 | 70.8 | 27.0 | 48.0 | 73.5 | 35.1 |
| Gemma 4 31B | 62.0 | 72.0 | 78.5 | 50.0 | 73.3 | 77.9 | 56.7 | 60.7 | 75.1 | 30.0 | 54.0 | 73.5 | 48.0 | 62.0 | 76.9 | 49.0 | 60.0 | 77.1 | 50.7 |
| Qwen3.8-27B | 70.0 | 76.0 | 86.5 | 67.3 | 76.0 | 86.6 | 58.7 | 64.7 | 78.6 | 42.0 | 54.0 | 77.3 | 56.0 | 65.0 | 83.2 | 62.0 | 68.0 | 88.4 | 60.5 |
| Kimi K3 | 72.0 | 81.3 | 75.2 | 70.0 | 83.3 | 76.5 | 71.3 | 77.3 | 72.3 | 56.0 | 72.0 | 77.2 | 72.0 | 81.0 | 69.1 | 72.0 | 79.0 | 72.8 | 69.3 |
| *Fine-tuned open VLM* | | | | | | | | | | | | | | | | | | | |
| Qwen3.6-35B-A3B (fine-tuned) | 64.0 | 70.7 | 89.3 | 58.7 | 79.3 | 85.4 | 50.7 | 64.0 | 78.9 | 36.0 | 54.0 | 78.5 | 47.0 | 55.0 | 85.8 | 54.0 | 64.0 | 84.1 | 52.9 |

</details>

## 🚀 Quick Start

**x86-64 Linux · Docker with Compose v2 · CPU rendering by default**

One `docker compose up` runs one episode. `compose.yaml` runs four services in
order: `fetch` installs the week into Docker volumes, `serve` runs the episode,
`agent` plays the robot against it, and `score` grades the run. The `ludius`
image installs the Linux `bpy` wheel, which exists for x86-64 only.

**1. Prepare.** You need:

- an OpenAI-compatible endpoint for the benchmark's own models (the people,
  the matcher, the judge);
- a model for the robot: any OpenAI-compatible server, an API or a local one.

Create `.env` once from the repository root. Keep it out of version control.

```bash
cp .env.example .env
echo "LUDIUS_REPORT_UID=$(id -u)" >> .env
```

The score JSON stays private to the specified user. For an existing `.env`,
set `LUDIUS_REPORT_UID` to the output of `id -u`. With rootless Docker, set
it to `0` so the container user maps to the host user.

**Example using OpenRouter for both endpoints.** Set the following entries
in `.env`, keeping the week, episode and run settings above them. Paste your
[OpenRouter API key](https://openrouter.ai/keys) into `LUDIUS_LLM_API_KEY`.
Compose expands the reference below so you only need to enter the key once.
Both the benchmark and the robot make billable requests.

```dotenv
LUDIUS_LLM_BASE_URL=https://openrouter.ai/api/v1
LUDIUS_LLM_API_KEY=
LUDIUS_LLM_MODEL_PREFIX=
LUDIUS_ACTOR_MODEL=openai/gpt-4o
LUDIUS_ACTOR_BASE_URL=https://openrouter.ai/api/v1
LUDIUS_ACTOR_PROVIDER=chat_completions
LUDIUS_ACTOR_API_KEY=${LUDIUS_LLM_API_KEY}
```

For a different provider, see [Models](#-models). Check the configuration
with `docker compose config --quiet` to avoid printing resolved credentials.

**2. Run.**

```bash
docker compose up --build
```

**3. Read the result** in `./runs/<LUDIUS_RUN>/episodes/<LUDIUS_EPISODE>/scores/`.
The report's fields are in [`ludius/README.md`](ludius/README.md#the-score-report).
Give every run a new `LUDIUS_RUN`; a run folder is written once.

**4. List a week's episodes**, once `fetch` has installed the week:

```bash
docker compose run --rm fetch    # once per week; a rerun changes nothing
docker compose run --rm --no-deps serve python -m serve --scenario <scenario> --list-episodes
```

`--no-deps` keeps `run` from starting `fetch` first. `compose.yaml` marks its
settings except `HF_TOKEN` required (`:?`), so fill in `.env` before any
`docker compose` command, this one included.

Rendering is on CPU by default. The first panorama of an episode takes about
95 s on 32 cores, and one of the example episodes in [Weeks](#-weeks) takes
about 15 minutes end to end.
For an NVIDIA GPU, give the `serve` service the GPU (`gpus: all` in
`compose.yaml`) and set `LUDIUS_RENDER_DEVICE=OPTIX` or `CUDA`.

<details>
<summary>The run folder, logs, and a robot model on the Docker host</summary>

- The run folder is `./runs/<LUDIUS_RUN>/` on the host, next to
  `compose.yaml`. Its layout is in
  [`ludius-agent/README.md`](ludius-agent/README.md#the-run-folder).
- Each service's output: `docker compose logs <service>`, for example
  `docker compose logs serve`. In this setup serve's output is not in the
  run folder.
- A robot model served on the Docker host is reached from the `agent`
  container as `host.docker.internal` (`compose.yaml` maps it to the host
  gateway, so it resolves on Linux Docker Engine too):
  `LUDIUS_ACTOR_BASE_URL=http://host.docker.internal:<port>/v1`. The server
  has to listen on an address the container can reach (`0.0.0.0`, not only
  `127.0.0.1`).

</details>

### A whole week without Docker

`ludius-eval` starts one `serve` per episode from a `ludius` checkout and runs
the week's episodes in order. See [`ludius-agent/README.md`](ludius-agent/README.md).

This path needs a platform `bpy` 5.1.2 has a wheel for, such as x86-64
Linux or macOS on Apple silicon. CI tests on Linux only. On macOS the renderer
defaults to `METAL`; on Linux set `LUDIUS_RENDER_DEVICE` (see
[`ludius/README.md`](ludius/README.md#render-device)). It needs:

- `uv` (it installs Python 3.13);
- a C compiler and libc headers (`gcc`, `libc6-dev` on Debian), which build
  `quickjs`;
- on Linux, the X11 and GL libraries Blender loads; `ludius/Dockerfile` lists
  them.

```bash
export LUDIUS_LLM_BASE_URL=<url> LUDIUS_LLM_API_KEY=<key>

cd ludius
uv sync --frozen --group ui
LUDIUS_SCRATCH=~/work/ludius/emily-mina uv run --frozen python tools/fetch.py week emily-mina --version v10.1

cd ../ludius-agent
uv sync --frozen
LUDIUS_SCRATCH=~/work/ludius/emily-mina LUDIUS_RENDER_DEVICE=CPU \
  uv run --frozen ludius-eval --scenario emily-mina-week-20261024 --run runs/emily-1 \
  --actor-model <model> --actor-base-url <url> [--actor-key-env <VAR>]

cd ../ludius
uv run --frozen python -m ludius.scoring.run ../ludius-agent/runs/emily-1/episodes/<episode>
```

Each week runs on its own `LUDIUS_SCRATCH`, because each week's grasp data is
its own.

## 📅 Weeks

| Week | Edition | Version | Scenario | Assets | Episodes (scored) | An example episode |
| --- | --- | --- | --- | --- | --- | --- |
| `emily-mina` | household: roommates | `v10.1` | `emily-mina-week-20261024` | `v1.1` | 224 (150) | `mon-0420-scene-01` |
| `hard-safety-week` | safety | `v7.2.1` | `hard-safety-week` | `v1.1` | 116 (100) | `mon-s2-meds-nadia` |
| `margaret-arthur` | household: older married couple | `v4.3.1` | `margaret-arthur-week` | `v1.1` | 188 (150) | `ep-2-1` |
| `seollal-week` | context-specific norms | `v9.1` | `seollal-week` | `v1.1` | 121 (100) | `mon-s001-hangwa-to-grandma` |
| `theo-aria` | household: engaged couple | `v10.3.1` | `theo-week-20260921` | `v1.1` | 172 (150) | `block-01-trial-1` |
| `multi-party-management-week` | multi-party management | `v4.2.1` | `multi-party-management-week` | `v2.1` | 151 (100) | `mon-0420-scene-03` |

A rough time for a whole week on CPU, derived rather than measured: the
week's episode count times the about 15 minutes one example episode took on
32 cores, so about 29 hours for `hard-safety-week` (116 episodes) and about
56 hours for `emily-mina` (224). Episodes differ in length.

The week and scenario ids are the names the data is staged and scored
under, so they stay as they are; the Edition column gives the paper's name.

The weeks are staged in the public Hugging Face dataset
[`ludo-robotics/ludius-bench`](https://huggingface.co/datasets/ludo-robotics/ludius-bench),
one folder per version, under CC BY 4.0; third-party assets keep their own
licenses, listed in the dataset card. Reading it needs no token. A version
is written once; a fix is the next version. One checkout (or one Docker
volume) holds one assets version. Switching between a `v1.1`
and a `v2.1` week means a new assets folder; with Docker, remove the volume
first (`docker volume rm ludius_assets`).

## 🤖 Models

- The benchmark's own models are set by `LUDIUS_LLM_BASE_URL`,
  `LUDIUS_LLM_API_KEY` and, when the endpoint names models with a prefix,
  `LUDIUS_LLM_MODEL_PREFIX`. Models are named by their OpenRouter ids:
  `z-ai/glm-5.3-flash` plays the people and resolves references,
  `deepseek/deepseek-v4.1-flash-1017` judges.
- The robot's model is yours. There is no default, and the key is optional.
  `LUDIUS_ACTOR_PROVIDER` (`--actor-provider`) names the API it speaks:
  - `chat_completions` for vLLM, SGLang or any `/v1/chat/completions` server;
  - `openai_responses`, the default in `.env.example`, for the OpenAI
    Responses API;
  - `anthropic` for the Anthropic Messages API.

## 🧱 Where it stops

- The benchmark exposes what the world can do: an observation, events,
  commands, and advancing time. It holds no memory for the robot and names
  no tools. Building the control system is the participant's work.
- Scoring reads only what serve writes into its `--run-dir`: the log, whose
  first line names the run's episodes, and one sealed evidence bundle per
  episode. A control system of your own writes nothing scoring reads.

## 📦 Repository

| Folder | What it is |
| --- | --- |
| [`ludius/`](ludius/README.md) | The benchmark: the simulator, the HTTP surface a robot drives (`serve`), scoring, and the tool that installs a week. |
| [`ludius-agent/`](ludius-agent/README.md) | An example control system for the robot, and the runner `ludius-eval`. You may replace it with your own. |
| [`ludius-gen/`](ludius-gen/README.md) | The generator that writes new weeks. Not needed to run the benchmark. |

## 📝 Citation

```bibtex
@misc{kim2026ludius,
  title = {{LUDIUS}: A Benchmark for Embodied Social Intelligence in Everyday Human-Robot Interactions},
  author = {Kim, Chaewon and Lee, Sangheon and Choi, Seyeon and Lee, Kangwook and Kim, Yea Seul},
  year = {2026},
  eprint = {2611.34328},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.34328}
}
```

## 📜 License

- Code: [Apache License 2.0](LICENSE). Files in this repository that came
  from elsewhere keep their own licenses, listed in
  [`THIRD_PARTY.md`](THIRD_PARTY.md).
- Ludius runs on `bpy` (Blender), which is GPL-3.0. It is installed from
  PyPI and not shipped here; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
- Data: the Hugging Face dataset
  [`ludo-robotics/ludius-bench`](https://huggingface.co/datasets/ludo-robotics/ludius-bench)
  is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), except
  third-party assets, which keep their own licenses as listed in the dataset
  card.
