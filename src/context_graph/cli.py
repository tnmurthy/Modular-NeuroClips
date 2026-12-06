"""
context_graph CLI — build a knowledge graph, query it, and prune context.

Usage (from the project root)::

    python -m src.context_graph index   --root . --out .context/graph.json \
        --include src,tests --concepts docs,.gsd
    python -m src.context_graph stats   --graph .context/graph.json
    python -m src.context_graph query   --graph .context/graph.json \
        --task "fix audio padding in render pipeline" --budget 4000 --hops 2
    python -m src.context_graph prune   --in transcript.txt --budget 3000
    python -m src.context_graph build-context \
        --graph .context/graph.json --task "..." --session turns.json \
        --budget 6000 --hops 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .graphify import build_graph, build_concept_only, KnowledgeGraph
from .pruner import prune_text, prune_session, build_context_packet, estimate_tokens


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load_turns(path: str):
    """Load a session from a file: JSON list of {role, content} OR plain text."""
    return _load_turns_from_text(_read(path))


def _load_turns_from_text(raw: str):
    """Parse session turns from JSON (list / {'turns': [...]}) or plain text."""
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "turns" in data:
            return data["turns"]
    except json.JSONDecodeError:
        pass
    paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
    return [{"role": "text", "content": p} for p in paragraphs]


def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2))


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------

def cmd_index(args) -> int:
    include = [d.strip() for d in (args.include or "").split(",") if d.strip()] or None
    concepts = [d.strip() for d in (args.concepts or "").split(",") if d.strip()] or None
    if args.concepts_off:
        concepts = None
    g = build_graph(
        root=args.root, out=args.out, include_dirs=include,
        concept_dirs=concepts, curated=not args.no_curated,
        link_imports=not args.no_link_imports, verbose=args.verbose,
    )
    if args.stats:
        _print_json(g.stats())
    return 0


def _load_graph(path: str) -> KnowledgeGraph:
    return KnowledgeGraph.load(path)


def cmd_stats(args) -> int:
    g = _load_graph(args.graph)
    _print_json(g.stats())
    return 0


def cmd_query(args) -> int:
    g = _load_graph(args.graph)
    result = g.retrieve(args.task, budget_tokens=args.budget, hops=args.hops)
    _print_json(result)
    return 0


def cmd_prune(args) -> int:
    if args.turns:
        raw = _read_stdin() if (args.stdin and not args.in_) else _read(args.in_)
        turns = _load_turns_from_text(raw)
        result = prune_session(turns, budget_tokens=args.budget,
                               keep_recent_turns=args.keep_recent)
        if args.json:
            _print_json(result)
        else:
            print(result["text"])
            print(f"\n[prune] {result['original_tokens']} -> {result['pruned_tokens']} "
                  f"tokens; kept {result['turns_kept']}/{result['turns_in']} turns, "
                  f"truncated={result['truncated']}", file=sys.stderr)
        return 0

    text = _read_stdin() if args.stdin else _read(args.in_)
    result = prune_text(text, budget_tokens=args.budget,
                        keep_recent_lines=args.keep_recent)
    if args.json:
        _print_json(result.to_dict())
    else:
        print(result.text)
        print(f"\n[prune] {result.original_tokens} -> {result.pruned_tokens} "
              f"tokens ({result.ratio:.0%}); kept {result.kept_lines}, "
              f"dropped {result.dropped_lines}, truncated={result.truncated}",
              file=sys.stderr)
    return 0


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _read_stdin() -> str:
    return sys.stdin.read()


def cmd_build_context(args) -> int:
    g = _load_graph(args.graph)
    session = _load_turns(args.session) if args.session else None
    packet = build_context_packet(
        task=args.task, graph=g, session=session,
        budget_tokens=args.budget, hops=args.hops,
        keep_recent_turns=args.keep_recent,
        render_markdown=not args.json,
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            if args.json:
                json.dump(packet, fh, indent=2)
            else:
                fh.write(packet["markdown"])
        print(f"[build-context] wrote {args.out} "
              f"({packet['stats']['total_used']} tokens / {packet['stats']['budget']})",
              file=sys.stderr)
    elif args.json:
        _print_json(packet)
    else:
        print(packet["markdown"])
    return 0


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.context_graph",
        description="Graphify-style knowledge graph + context-pruning layer.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="build a knowledge graph and save JSON")
    pi.add_argument("--root", default=".", help="project root (default .)")
    pi.add_argument("--out", default=".context/graph.json",
                    help="output JSON path (default .context/graph.json)")
    pi.add_argument("--include", default="",
                    help="comma-list of subdirs to walk (default: all .py)")
    pi.add_argument("--concepts", default="",
                    help="comma-list of dirs with .md concepts (default docs,.gsd)")
    pi.add_argument("--concepts-off", action="store_true",
                    help="skip concept extraction")
    pi.add_argument("--no-curated", action="store_true",
                    help="skip curated agent-topology overlay edges")
    pi.add_argument("--no-link-imports", action="store_true",
                    help="do not resolve inter-module import edges")
    pi.add_argument("--stats", action="store_true", help="print stats after building")
    pi.add_argument("--verbose", action="store_true")
    pi.set_defaults(func=cmd_index)

    ps = sub.add_parser("stats", help="print stats for a saved graph")
    ps.add_argument("--graph", required=True)
    ps.set_defaults(func=cmd_stats)

    pq = sub.add_parser("query", help="retrieve a relevant subgraph for a task")
    pq.add_argument("--graph", required=True)
    pq.add_argument("--task", required=True)
    pq.add_argument("--budget", type=int, default=4000)
    pq.add_argument("--hops", type=int, default=2)
    pq.set_defaults(func=cmd_query)

    pp = sub.add_parser("prune", help="prune a text blob or session to a budget")
    pp.add_argument("--in", dest="in_", help="input file (omit with --stdin)")
    pp.add_argument("--stdin", action="store_true", help="read text from stdin")
    pp.add_argument("--turns", action="store_true",
                    help="treat --in as a session (JSON list or text paragraphs)")
    pp.add_argument("--budget", type=int, default=4000)
    pp.add_argument("--keep-recent", type=int, default=25,
                    help="lines (text mode) or turns (session mode) to always keep")
    pp.add_argument("--json", action="store_true", help="emit full JSON result")
    pp.set_defaults(func=cmd_prune)

    pcb = sub.add_parser("build-context",
                         help="assemble a token-budgeted context packet")
    pcb.add_argument("--graph", required=True)
    pcb.add_argument("--task", required=True)
    pcb.add_argument("--session", help="session file (JSON list / text)")
    pcb.add_argument("--budget", type=int, default=6000)
    pcb.add_argument("--hops", type=int, default=2)
    pcb.add_argument("--keep-recent", type=int, default=6,
                     help="session turns to keep verbatim")
    pcb.add_argument("--out", help="write packet to this file instead of stdout")
    pcb.add_argument("--json", action="store_true", help="emit full JSON packet")
    pcb.set_defaults(func=cmd_build_context)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
