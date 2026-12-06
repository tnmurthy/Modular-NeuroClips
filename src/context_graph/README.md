# context_graph

A **Graphify-style Knowledge Graph + Context-Pruning layer** for an agent's
build context. It turns a static codebase *and* a live session transcript into a
token-budgeted "context packet" — the relevant slice of the world, not the raw
transcript — so a model can act with the right facts at a fixed token cost.

Pure Python standard library (Python 3.10+, no third-party deps). Cheap to
refresh: rebuild the index after code changes, then query/prune at request time.

```
from src.context_graph import build_graph, build_context_packet

g = build_graph(root=".", include_dirs=["src", "tests"], concept_dirs=["docs", ".gsd"])
packet = build_context_packet(
    task="fix the audio padding in the render pipeline",
    graph=g,
    session=recent_turns,            # optional live session
    budget_tokens=6000,
)
# packet["markdown"] -> paste into the agent's context instead of the raw transcript
```

## What it does

Two layers, one goal (keep the agent's context tight and on-task):

1. **Knowledge graph** (`graphify.py`) — walk the Python AST to build nodes for
   modules, classes, methods, functions and `is`/`inheritance` edges; add a
   *curated* agent-topology overlay (e.g. `DirectorAgent → Scriptwriter /
   VoiceDirector / …` binding the Pydantic contracts); extract *concept* nodes
   from markdown headings in `docs/` and `.gsd/`; resolve inter-module
   **import** edges (absolute, same-package, and relative).
2. **Context pruner** (`pruner.py`) — score each line/turn by signal
   (paths, commit hashes, numbers/units, `VERIFIED`/`UNVERIFIED` flags), keep
   the high-signal + recent material, and collapse the rest into
   `[… N lines compressed …]` markers so the result fits a token budget.

`build_context_packet` stitches the two: a relevant subgraph (retrieved by
task + a small BFS radius) plus a pruned session, both packed into one
`budget_tokens` envelope with a human-readable markdown view.

## CLI

Run from the project root. The module entry point is
`python -m src.context_graph`.

```bash
# 1. Build & cache the knowledge graph
python -m src.context_graph index \
    --root . --out .context/graph.json \
    --include src,tests --concepts docs,.gsd --stats

# 2. Inspect a saved graph
python -m src.context_graph stats --graph .context/graph.json

# 3. Retrieve a relevant subgraph for a task
python -m src.context_graph query \
    --graph .context/graph.json \
    --task "voice synthesis and audio pipeline" --budget 1500 --hops 2

# 4. Prune a raw blob or a session to a budget
python -m src.context_graph prune --in transcript.txt --budget 3000
python -m src.context_graph prune --in turns.json --turns --budget 2000

# 5. Assemble a token-budgeted context packet
python -m src.context_graph build-context \
    --graph .context/graph.json \
    --task "fix audio padding in render pipeline" \
    --session .context/turns.json --budget 3000 --hops 2 \
    --out .context/packet.md
```

### Subcommand reference

| subcommand | key flags | notes |
|---|---|---|
| `index` | `--root --out --include --concepts --concepts-off --no-curated --no-link-imports --stats` | writes the graph JSON; `--include`/`--concepts` are comma-lists |
| `stats` | `--graph` | node/edge counts, per-kind & per-relation breakdown, token estimate |
| `query` | `--graph --task --budget --hops` | BFS subgraph around the task; emits JSON |
| `prune` | `--in/--stdin --turns --budget --keep-recent --json` | `--turns` treats input as a session; else a text blob |
| `build-context` | `--graph --task --session --budget --hops --keep-recent --out --json` | the end-to-end packet assembler |

## Python API

```python
from src.context_graph import (
    build_graph, build_concept_only, KnowledgeGraph,
    prune_text, prune_session, build_context_packet,
    estimate_tokens, line_signal,
)
```

- `build_graph(root, out=None, include_dirs=None, concept_dirs=None,
  curated=True, link_imports=True, verbose=False) -> KnowledgeGraph`
- `KnowledgeGraph.load(path)` / `KnowledgeGraph.save(path)` — JSON round-trip
- `graph.retrieve(query, budget_tokens=4000, hops=2) -> dict`
- `prune_text(text, budget_tokens=4000, keep_recent_lines=25,
  keep_recent_from_head=3, min_keep_signal=1.0) -> PruneResult`
- `prune_session(turns, budget_tokens=4000, keep_recent_turns=6,
  min_keep_signal=1.0) -> dict`
- `build_context_packet(task, graph, session=None, budget_tokens=6000,
  hops=2, keep_recent_turns=6, render_markdown=True) -> dict`

## Refresh cadence

Rebuild the index whenever the codebase changes:

```bash
python -m src.context_graph index --root . --out .context/graph.json \
    --include src,tests --concepts docs,.gsd --stats
```

The graph is a cache, not a live mirror — query/prune against the cached
`.context/graph.json` and refresh after edits.

## Properties & caveats

- **Import resolution is name-based, not a precise control-flow graph.** Same-
  package, relative, and absolute imports resolve to real module nodes;
  genuinely ambiguous or unresolved imports are *skipped* rather than recorded
  as dangling edges. This is a deliberate, documented property.
- **Concept nodes** come from markdown headings in `concept_dirs` (the heading
  text itself, plus any `**bold**` sub-terms, length ≥ 3), de-duplicated and
  order-preserving.
- **Token estimate** is a coarse char/4 heuristic (`estimate_tokens`), good
  enough for budgeting.
- `.context/` is a generated cache (git-ignored); only the package source and
  the test suite are versioned.

## Tests

```bash
python -m pytest tests/test_context_graph.py -v
```

Covers module/class extraction, the curated topology overlay, import-edge
wiring (no dangling targets), concept-node extraction, JSON round-trip,
budgeted retrieval, line/session pruning, and packet assembly.

See [`HOOK.md`](./HOOK.md) for wiring this into an agent's pre-build step.
