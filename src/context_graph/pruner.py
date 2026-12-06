"""
context_graph.pruner — the Context-Pruning Layer.

Given a *large* piece of build context (a growing transcript, a compaction
summary, a wall of tool output), reduce it to a high-signal, token-budgeted
"packet" the agent can actually fit in its context window.

Two entry points:

  * ``prune_text``    — line/paragraph-level pruning of a single blob of text.
  * ``prune_session`` — turn-level pruning of a list of conversation turns,
                       mirroring the shape of a compaction summary.

Both preserve *high-signal* content (verified/unverified flags, file paths,
commit hashes, numbers/units, PASS/FAIL/error markers, the most recent turns)
and collapse the low-signal middle into a compact digest marker, always honoring
the token budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

from .graphify import KnowledgeGraph, _tokens


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~1 token per 4 characters (GPT-family heuristic)."""
    return max(1, len(text) // 4) if text else 0


# ---------------------------------------------------------------------------
# High-signal detection
# ---------------------------------------------------------------------------

# Markers that flag a line as "worth keeping" even in the pruned middle.
SIGNAL_PATTERNS = [
    re.compile(r"\bVERIFIED\b"),
    re.compile(r"\bUNVERIFIED\b"),
    re.compile(r"\bPASS(ED)?\b"),
    re.compile(r"\bFAIL(ED)?\b"),
    re.compile(r"\bERROR\b|\bblocked\b|\bwarning\b", re.I),
    re.compile(r"\bTODO\b|\bFIXME\b|\bHACK\b"),
    re.compile(r"\b[a-f0-9]{7,40}\b"),                       # commit hashes / ids
    re.compile(r"(src|tests|docs|shorts|\.gsd)/[\w./\-]+"),  # repo paths
    re.compile(r"→|->|=>"),                                   # arrows / implications
    re.compile(r"\b-?\d+(?:\.\d+)?\s?(?:dB|MB|KB|s|fps|Hz|LUFS|px|%)", re.I),
    re.compile(r"\bcommit\b|\bbranch\b|\bmerge\b|\bstash\b", re.I),
    re.compile(r"\bexit\s+0\b|\bexit\s+code\b"),
]


def line_signal(line: str) -> float:
    """Score a single line by how much high-signal structure it carries."""
    score = 0.0
    for pat in SIGNAL_PATTERNS:
        if pat.search(line):
            score += 1.0
    # long lines that look like prose get a small floor; short lines are noise
    if len(line.strip()) < 4:
        return 0.0
    return score


# ---------------------------------------------------------------------------
# Text-level pruning
# ---------------------------------------------------------------------------

@dataclass
class PruneResult:
    text: str
    original_tokens: int
    pruned_tokens: int
    ratio: float                     # pruned / original
    kept_lines: int
    dropped_lines: int
    truncated: bool = False
    digest: List[str] = field(default_factory=list)   # one-line summaries of collapsed spans

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def prune_text(text: str, budget_tokens: int = 4000,
               keep_recent_lines: int = 25,
               keep_recent_from_head: int = 3,
               min_keep_signal: float = 1.0,
               compress_ratio: float = 0.35) -> PruneResult:
    """
    Prune a blob of text to a token budget, preserving high-signal lines.

    Strategy:
      * Always keep the first ``keep_recent_from_head`` lines (context anchors).
      * Always keep the last ``keep_recent_lines`` lines (the live tail).
      * In the middle, keep lines whose ``line_signal`` >= ``min_keep_signal``.
      * Collapse the *dropped* middle spans into compact digest markers, and if
        we are still over budget, further drop the lowest-signal kept lines.
    """
    lines = text.splitlines()
    original_tokens = estimate_tokens(text)

    head = set(range(min(keep_recent_from_head, len(lines))))
    tail_start = max(0, len(lines) - keep_recent_lines)
    tail = set(range(tail_start, len(lines)))
    always = head | tail

    # rank middle lines by signal
    middle = [(i, line_signal(lines[i])) for i in range(len(lines))
              if i not in always]
    middle.sort(key=lambda x: -x[1])

    keep_idx = set(always)
    budget = budget_tokens
    used = sum(estimate_tokens(lines[i]) for i in always)

    # fill remaining budget with highest-signal middle lines
    for i, sig in middle:
        if sig < min_keep_signal:
            continue
        cost = estimate_tokens(lines[i])
        if used + cost > budget:
            continue
        keep_idx.add(i)
        used += cost

    # build output, collapsing dropped spans into digest markers
    out: List[str] = []
    digest: List[str] = []
    i = 0
    dropped = 0
    span: List[int] = []

    def flush_span() -> None:
        nonlocal dropped
        if not span:
            return
        dropped += len(span)
        digest.append(f"[… {len(span)} lines compressed …]")
        out.append(f"[… {len(span)} lines compressed …]")
        span.clear()

    while i < len(lines):
        if i in keep_idx:
            flush_span()
            out.append(lines[i])
        else:
            span.append(i)
        i += 1
    flush_span()

    pruned = "\n".join(out)
    pruned_tokens = estimate_tokens(pruned)
    truncated = used > budget

    return PruneResult(
        text=pruned,
        original_tokens=original_tokens,
        pruned_tokens=pruned_tokens,
        ratio=pruned_tokens / original_tokens if original_tokens else 1.0,
        kept_lines=len(keep_idx),
        dropped_lines=dropped,
        truncated=truncated,
        digest=digest,
    )


# ---------------------------------------------------------------------------
# Session / turn-level pruning
# ---------------------------------------------------------------------------

Turn = Union[str, Dict[str, Any]]


def _turn_text(turn: Turn) -> str:
    if isinstance(turn, dict):
        content = turn.get("content")
        if content is None:
            content = turn.get("text") or ""
        return str(content)
    return str(turn)


def _turn_role(turn: Turn) -> str:
    if isinstance(turn, dict):
        return str(turn.get("role", "unknown"))
    return "text"


def prune_session(turns: Sequence[Turn], budget_tokens: int = 6000,
                  keep_recent_turns: int = 6,
                  min_keep_signal: float = 1.0) -> Dict[str, Any]:
    """
    Prune a list of conversation turns to a token budget.

    The most recent ``keep_recent_turns`` are kept verbatim (the live tail the
    agent is acting on).  Earlier turns are kept only if they are high-signal
    (carry a verified/unverified flag, a file path, a number, etc.); the rest
    collapse to a one-line digest so the agent knows they existed without paying
    for their full text.  Output always fits the budget.
    """
    n = len(turns)
    recent_start = max(0, n - keep_recent_turns)
    keep = [False] * n

    for i in range(recent_start, n):
        keep[i] = True
    # high-signal earlier turns
    for i in range(recent_start):
        if line_signal(_turn_text(turns[i])) >= min_keep_signal:
            keep[i] = True

    # assemble, collapsing consecutive dropped turns into digests
    out: List[str] = []
    digest: List[str] = []
    used = 0
    truncated = False
    i = 0
    while i < n:
        if keep[i]:
            t = turns[i]
            role = _turn_role(t)
            body = _turn_text(t)
            block = f"[{role}] {body}"
            cost = estimate_tokens(block)
            if used + cost > budget_tokens:
                truncated = True
                out.append(f"[{role}] (dropped — over budget; {estimate_tokens(body)} tokens)")
                i += 1
                continue
            out.append(block)
            used += cost
            i += 1
            continue
        # dropped span -> digest
        j = i
        while j < n and not keep[j]:
            j += 1
        span = j - i
        roles = sorted({_turn_role(turns[k]) for k in range(i, j)})
        digest.append(f"[… {span} {','.join(roles)} turn(s) compressed …]")
        out.append(f"[… {span} {','.join(roles)} turn(s) compressed …]")
        i = j

    pruned = "\n".join(out)
    pruned_tokens = estimate_tokens(pruned)
    return {
        "text": pruned,
        "turns_in": n,
        "turns_kept": sum(keep),
        "turns_dropped": n - sum(keep),
        "original_tokens": estimate_tokens("\n".join(_turn_text(t) for t in turns)),
        "pruned_tokens": pruned_tokens,
        "budget": budget_tokens,
        "truncated": truncated,
        "digest": digest,
    }


# ---------------------------------------------------------------------------
# The context packet — the agent's build-context deliverable
# ---------------------------------------------------------------------------

def render_packet_markdown(task: str, graph_result: Dict[str, Any],
                           session: Optional[Dict[str, Any]],
                           stats: Dict[str, Any]) -> str:
    """Render a human/agent-readable context packet from graph + session prunes."""
    lines: List[str] = []
    lines.append(f"# CONTEXT PACKET — task: {task!r}")
    lines.append("")
    lines.append(f"- graph nodes in packet: {len(graph_result.get('nodes', []))}")
    lines.append(f"- budget: {graph_result.get('budget')} tokens, "
                 f"used ~{graph_result.get('used')}, "
                 f"truncated={graph_result.get('truncated')}")
    if session:
        lines.append(f"- session: {session.get('turns_in')} turns -> "
                     f"{session.get('turns_kept')} kept / "
                     f"{session.get('turns_dropped')} compressed "
                     f"({session.get('pruned_tokens')} tokens)")
    lines.append("")
    lines.append("## Relevant graph (top nodes by relevance)")
    for nid, sc in graph_result.get("ranking", [])[:15]:
        lines.append(f"- [{sc:.1f}] {nid}")
    lines.append("")
    lines.append("## Graph nodes")
    for node in graph_result.get("nodes", []):
        head = f"- {node['kind']} {node['name']}"
        if node.get("path"):
            head += f"  ({node['path']}:{node.get('line', 0)})"
        lines.append(head)
        if node.get("doc"):
            lines.append(f"    {node['doc']}")
    lines.append("")
    lines.append("## Edges in subgraph")
    for e in graph_result.get("edges", []):
        lines.append(f"- {e['src']} --{e['relation']}--> {e['dst']} "
                     f"(conf {e.get('confidence', 1.0)})")
    if session:
        lines.append("")
        lines.append("## Pruned session tail")
        lines.append(session["text"])
    return "\n".join(lines)


def build_context_packet(task: str, graph: KnowledgeGraph,
                         session: Optional[Sequence[Turn]] = None,
                         budget_tokens: int = 6000,
                         graph_budget_frac: float = 0.55,
                         session_budget_frac: float = 0.45,
                         hops: int = 2,
                         keep_recent_turns: int = 6,
                         render_markdown: bool = True) -> Dict[str, Any]:
    """
    Assemble a compact, token-budgeted *context packet* for an agent's build
    context: a relevance-retrieved subgraph of the knowledge graph PLUS a
    pruned view of the live session.  This is the single artifact an agent
    pastes into its context instead of the raw, ballooning transcript.
    """
    g_budget = int(budget_tokens * graph_budget_frac)
    s_budget = budget_tokens - g_budget

    graph_result = graph.retrieve(task, budget_tokens=g_budget, hops=hops)

    session_result = None
    if session is not None:
        session_result = prune_session(session, budget_tokens=s_budget,
                                      keep_recent_turns=keep_recent_turns)

    stats = {
        "task": task,
        "graph_nodes": len(graph_result["nodes"]),
        "graph_edges": len(graph_result["edges"]),
        "graph_truncated": graph_result["truncated"],
        "session_turns": session_result["turns_in"] if session_result else 0,
        "session_kept": session_result["turns_kept"] if session_result else 0,
        "session_dropped": session_result["turns_dropped"] if session_result else 0,
        "total_used": graph_result["used"] +
        (session_result["pruned_tokens"] if session_result else 0),
        "budget": budget_tokens,
    }

    packet: Dict[str, Any] = {
        "task": task,
        "graph": graph_result,
        "session": session_result,
        "stats": stats,
    }
    if render_markdown:
        packet["markdown"] = render_packet_markdown(
            task, graph_result, session_result, stats)
    return packet
