"""
context_graph — a Graphify-style Knowledge Graph + Context-Pruning layer.

Public surface::

    from src.context_graph import build_graph, KnowledgeGraph
    from src.context_graph import prune_text, prune_session, build_context_packet

Intended use (pre-build hook for an agent's context)::

    g = build_graph(root=".", include_dirs=["src", "tests"])   # or load cached
    packet = build_context_packet(
        task="fix the audio padding in the render pipeline",
        graph=g,
        session=recent_turns,
        budget_tokens=6000,
    )
    # paste packet["markdown"] into the agent's context instead of the raw
    # transcript; refresh g after code changes with `python -m src.context_graph index`.
"""

from .graphify import (
    KnowledgeGraph,
    GraphNode,
    GraphEdge,
    build_graph,
    build_concept_only,
)
from .pruner import (
    estimate_tokens,
    line_signal,
    prune_text,
    prune_session,
    build_context_packet,
)

__all__ = [
    "KnowledgeGraph",
    "GraphNode",
    "GraphEdge",
    "build_graph",
    "build_concept_only",
    "estimate_tokens",
    "line_signal",
    "prune_text",
    "prune_session",
    "build_context_packet",
]

__version__ = "0.1.0"
