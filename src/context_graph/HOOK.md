# HOOK.md — wiring `context_graph` into an agent's pre-build step

`context_graph` is a **standalone layer** — it does not patch the agent's core
runtime. The integration is a *hook the agent calls before a build*: refresh the
graph, assemble a token-budgeted context packet, and feed the packet's markdown
to the model **instead of the raw transcript**. The raw session stays on disk;
only the compressed, on-task slice enters the model.

## Why

Long agent sessions grow a transcript that is mostly noise: repeated tool
output, low-signal chatter, off-task turns. Pasting the whole transcript into
the next model call is expensive and dilutes the signal. `context_graph`
collapses that to a budgeted packet: the relevant subgraph of the codebase
plus the high-signal + recent turns, each marked `[… N … compressed …]` where
something was dropped.

## Pre-build recipe (Python)

```python
from src.context_graph import build_graph, build_context_packet

# 1. Refresh the graph after code changes (or load the cached one).
g = build_graph(root=".", include_dirs=["src", "tests"],
                concept_dirs=["docs", ".gsd"])
# g.save(".context/graph.json")   # optional: cache for the next call

# 2. Build the packet from the *current* task + the *live* session.
packet = build_context_packet(
    task="fix the audio padding in the render pipeline",
    graph=g,
    session=recent_turns,        # [{"role","content"}, ...] — the live transcript
    budget_tokens=6000,          # the whole point: a hard envelope
)

# 3. Feed the packet to the model, not the raw transcript.
prompt = packet["markdown"]      # human-readable; pass this to the LLM
# packet["graph"] / packet["session"] are the structured halves if needed.
```

## Pre-build recipe (CLI)

```bash
# after code changes: refresh the cached graph
python -m src.context_graph index --root . --out .context/graph.json \
    --include src,tests --concepts docs,.gsd --stats

# at build time: assemble the packet the agent will actually read
python -m src.context_graph build-context \
    --graph .context/graph.json \
    --task "$CURRENT_TASK" \
    --session .context/turns.json \
    --budget 6000 --hops 2 --out .context/packet.md
# hand .context/packet.md to the model
```

## Refresh cadence

- **After code changes** — rebuild the index (`index`). The graph is a cache,
  not a live mirror; stale edges mislead the retriever.
- **Before each build** — call `build-context` with the *current* task and the
  *current* session; the graph can stay cached, the packet is per-task.
- **Cheap** — pure stdlib, no model calls, no network; a full index of this
  repo is sub-second.

## Sizing the budget

`budget_tokens` is the hard cap on the assembled packet (graph slice + pruned
session). Start around 4000–6000 and watch `packet["stats"]["total_used"]`:
if `truncated` is true in the prune stats, the budget was too tight for the
session — raise it or drop `--hops`. `query` is the cheaper probe for "is the
right subgraph reachable at budget B?".

## Invariants the hook relies on

- **No dangling import edges.** Unresolvable imports are skipped, never recorded
  as targets that don't exist (verified by the test suite).
- **High-signal lines survive pruning.** Paths, commit hashes, numbers/units and
  `VERIFIED`/`UNVERIFIED` flags are kept even when they sit in the old middle;
  only low-signal runs collapse into `[… N … compressed …]` markers.
- **The recent tail is always kept** (`keep_recent_turns`), so the live
  working context never silently disappears.

## Out of scope

This hook does **not** modify Hermes Agent's core runtime, scheduler, or tool
dispatch. It is an external CLI/library the agent invokes — the same contract a
`pre-build` shell hook or a Python call in the build pipeline would use.
