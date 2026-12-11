"""Fresh-only command line; credentials are explicit environment lookups."""

import argparse
import os
import sys
from pathlib import Path

from ludius_agent.binding import PROVIDERS, Model
from ludius_agent.environment.toolset import load
from ludius_agent.runner.config import HUMAN_MODEL, LUDIUS_ROOT, RunConfig
from ludius_agent.runner.evaluation import evaluate
from ludius_agent.runner.records import INTERRUPTIONS, failures


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--scenario", required=True)
    result.add_argument("--run", required=True, type=Path)
    result.add_argument("--ludius-root", type=Path, default=LUDIUS_ROOT)
    result.add_argument(
        "--serve-url",
        help="a serve already running, as in a container beside this one, in place of "
        "one started from --ludius-root; it runs the one episode it was started with",
    )
    result.add_argument(
        "--episodes",
        default="",
        help="comma-separated week entries to run; default is the whole week",
    )
    result.add_argument(
        "--no-memory",
        action="store_true",
        help="explicit test feature: write no memory and offer no memory tool",
    )
    result.add_argument(
        "--history-in-prompt",
        action="store_true",
        help="ablation: put the week's earlier scenes whole in the system message; "
        "writes no memory and offers no memory tool",
    )
    result.add_argument(
        "--tools",
        default="default",
        help="how commands become the model's tools: default (this suite's tools), "
        "served (ablation: the benchmark's commands under their own schemas, answered "
        "as JSON) or a .py file whose TOOLSET is a ludius_agent.environment.toolset.Toolset",
    )
    result.add_argument(
        "--plain-context",
        action="store_true",
        help="ablation: one-sentence system message, the newest 30 frames as JPEG, "
        "no compaction, no face boxes",
    )
    result.add_argument(
        "--memory-cache",
        type=Path,
        help="where the store after each past is kept (default <run>/memory); "
        "a rerun names its first run's so it writes on from the same memory",
    )
    result.add_argument("--render-width", type=int, default=1920, help="panorama width in pixels")
    result.add_argument(
        "--no-face-boxes",
        action="store_true",
        help="leave the frame undrawn; the people in view are still named in text",
    )
    result.add_argument("--no-renderer", action="store_true", help="explicit test feature")
    result.add_argument("--same-instant-limit", type=int, default=64)
    result.add_argument("--total-policy-limit", type=int, default=300)
    result.add_argument("--operation-timeout", type=float, default=600)
    result.add_argument("--http-timeout", type=float, default=600)
    result.add_argument("--ready-timeout", type=float, default=600)
    result.add_argument(
        "--human-model",
        default=HUMAN_MODEL,
        help="the model ludius has play the people, on the benchmark's endpoint "
        "(LUDIUS_LLM_BASE_URL and LUDIUS_LLM_API_KEY)",
    )
    # The robot's models are the participant's choice: there is no default
    # model or endpoint, and the key is optional (a local server takes none).
    # aux compacts the context and memory writes the robot's memory of the
    # earlier scenes; each takes the actor's endpoint unless given its own.
    result.add_argument("--actor-model", required=True)
    result.add_argument("--actor-base-url", required=True)
    result.add_argument("--actor-provider", choices=PROVIDERS, default="openai_responses")
    result.add_argument("--actor-key-env", help="environment variable holding the key, if any")
    for role in ("aux", "memory"):
        result.add_argument(f"--{role}-model", help="default: the actor's")
        result.add_argument(f"--{role}-base-url", help="default: the actor's")
        result.add_argument(f"--{role}-provider", choices=PROVIDERS, help="default: the actor's")
        result.add_argument(f"--{role}-key-env", help="default: the actor's")
    for role, reasoning in (("actor", "low"), ("aux", "low"), ("memory", "medium")):
        result.add_argument(f"--{role}-context", type=int, default=100000)
        result.add_argument(f"--{role}-max-tokens", type=int, default=8000)
        result.add_argument(f"--{role}-reasoning", default=reasoning)
    return result


def endpoint(args, role: str, field: str):
    """A role's setting, or the actor's when the role names none. The key goes
    with the endpoint: a role on its own base URL never gets the actor's key."""
    own = getattr(args, f"{role}_{field}")
    if field == "key_env" and getattr(args, f"{role}_base_url") is not None:
        return own
    return getattr(args, f"actor_{field}") if own is None else own


def key(name: str | None) -> str:
    """No variable named sends no key; a named one must hold one."""
    if name is None:
        return ""
    value = os.environ.get(name, "")
    if not value.strip():
        raise ValueError(f"{name} is unset or empty")
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    try:

        def model(role):
            return Model(
                provider=endpoint(args, role, "provider"),
                name=endpoint(args, role, "model"),
                context=getattr(args, f"{role}_context"),
                max_tokens=getattr(args, f"{role}_max_tokens"),
                reasoning_effort=getattr(args, f"{role}_reasoning"),
                parallel_tool_calls=role == "actor",
                tool_choice="auto" if role == "actor" else "none",
                api_key=key(endpoint(args, role, "key_env")),
                base_url=endpoint(args, role, "base_url"),
                operation_timeout=args.operation_timeout,
            )

        config = RunConfig(
            run=args.run,
            scenario=args.scenario,
            actor=model("actor"),
            aux=model("aux"),
            episodes=tuple(name for name in args.episodes.split(",") if name),
            memory=None if args.no_memory or args.history_in_prompt else model("memory"),
            history_in_prompt=args.history_in_prompt,
            tools=load(args.tools),
            plain_context=args.plain_context,
            memory_cache=args.memory_cache,
            render_width=args.render_width,
            no_renderer=args.no_renderer,
            face_boxes=not args.no_face_boxes,
            same_instant_limit=args.same_instant_limit,
            total_policy_limit=args.total_policy_limit,
            http_timeout=args.http_timeout,
            ready_timeout=args.ready_timeout,
            ludius_root=args.ludius_root,
            human_model=args.human_model,
            serve_url=args.serve_url,
        )
        evaluate(config)
    except BaseException as error:
        print("evaluation stopped: " + ", ".join(failures(error)), file=sys.stderr)
        return 2 if INTERRUPTIONS.isdisjoint(failures(error)) else 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
