"""
Tests for the context_graph layer: knowledge-graph builder + context pruner.

These run against the *real* codebase (src/, tests/) so they double as a
regression check that the topology overlay stays wired as the code evolves.
"""

import json
import os

import pytest

from src.context_graph import (
    build_graph,
    KnowledgeGraph,
    prune_text,
    prune_session,
    build_context_packet,
    estimate_tokens,
)
from src.context_graph.graphify import _concept_terms


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# graph builder
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def graph():
    return build_graph(ROOT, include_dirs=["src", "tests"],
                       concept_dirs=["docs", ".gsd"], curated=True)


def test_graph_has_modules_and_classes(graph):
    assert graph.stats()["nodes"] > 50
    kinds = {n.kind for n in graph.nodes.values()}
    assert {"module", "class", "function"} <= kinds


def test_agent_topology_orchestrates_edges(graph):
    """DirectorAgent should 'orchestrates' the workers via the curated overlay."""
    dsts = {e.dst for e in graph.edges if e.relation == "orchestrates"}
    # find the DirectorAgent node id
    director = [n for n in graph.nodes.values()
                if n.name == "DirectorAgent" and n.kind == "class"]
    assert director, "DirectorAgent class node must exist"
    did = director[0].id
    outs = [e for e in graph.edges if e.relation == "orchestrates" and e.src == did]
    assert len(outs) >= 3, "DirectorAgent should orchestrate >=3 workers"


def test_imports_edge_wiring(graph):
    """At least one inter-module import edge should connect two real modules."""
    import_edges = [e for e in graph.edges if e.relation == "imports"]
    assert len(import_edges) > 0
    # every import edge should have both endpoints as real module nodes
    for e in import_edges[:20]:
        assert e.src in graph.nodes
        assert e.dst in graph.nodes


def test_concept_nodes_from_docs(graph):
    concepts = [n for n in graph.nodes.values() if n.kind == "concept"]
    assert len(concepts) > 10, "concept nodes should be extracted from docs/.gsd"
    names = " ".join(n.name for n in concepts)
    assert "Director-Led" in names or "Persona" in names or "AV Sync" in names


def test_concept_terms_helper():
    terms = _concept_terms("3.2 **POST** /api/v1/voice/synthesize-file")
    assert "POST" in terms
    assert any("synthesize" in t for t in terms)


def test_graph_roundtrip(tmp_path):
    g = build_graph(ROOT, include_dirs=["src"], curated=False, link_imports=False,
                    concept_dirs=None)
    p = tmp_path / "g.json"
    g.save(str(p))
    g2 = KnowledgeGraph.load(str(p))
    assert g2.stats()["nodes"] == g.stats()["nodes"]
    assert len(g2.edges) == len(g.edges)


# ---------------------------------------------------------------------------
# relevance retrieval
# ---------------------------------------------------------------------------

def test_retrieve_within_budget(graph):
    res = graph.retrieve("voice synthesis audio pipeline",
                         budget_tokens=800, hops=2)
    assert res["used"] <= 800, f"used {res['used']} exceeds 800 budget"
    names = " ".join(n["name"] for n in res["nodes"])
    assert "VoiceCloner" in names or "VoiceDirectorAgent" in names


def test_retrieve_empty_query(graph):
    res = graph.retrieve("", budget_tokens=100)
    assert res["used"] <= 100


# ---------------------------------------------------------------------------
# pruner
# ---------------------------------------------------------------------------

def test_estimate_tokens():
    assert estimate_tokens("abcd") >= 1
    assert estimate_tokens("") == 0
    assert estimate_tokens("x" * 400) >= 100


def test_prune_text_collapses_low_signal():
    text = "\n".join([
        "VERIFIED: build passed",
        "this is just filler noise with no signal whatsoever at all",
        "more filler noise padding that should get compressed away",
        "even more filler here that is not useful in any way",
        "completely useless padding line for the pruner to drop",
        "UNVERIFIED: the canonical url is login walled",
    ])
    res = prune_text(text, budget_tokens=500, keep_recent_lines=1,
                     keep_recent_from_head=1, min_keep_signal=1.0)
    # high-signal bookends survive; the low-signal middle collapses
    assert "VERIFIED" in res.text
    assert "UNVERIFIED" in res.text
    assert "compressed" in res.text
    assert res.dropped_lines >= 2
    assert res.pruned_tokens < res.original_tokens


def test_prune_session_keeps_recent(graph):
    turns = [
        {"role": "user", "content": "old filler turn one"},
        {"role": "assistant", "content": "old filler turn two low signal"},
        {"role": "user", "content": "VERIFIED thing that matters here"},
        {"role": "assistant", "content": "recent turn alpha"},
        {"role": "user", "content": "recent turn beta"},
    ]
    res = prune_session(turns, budget_tokens=4000, keep_recent_turns=2)
    assert res["turns_in"] == 5
    # recent 2 always kept
    assert res["turns_kept"] >= 2
    # the VERIFIED turn should be kept as high-signal even though it's old
    assert "VERIFIED" in res["text"]
    assert res["pruned_tokens"] <= 4000


def test_build_context_packet(graph):
    turns = [
        {"role": "user", "content": "fix the audio padding"},
        {"role": "assistant", "content": "lots of low signal chatter here"},
        {"role": "user", "content": "ok add a progress bar"},
    ]
    pkt = build_context_packet(
        task="fix audio padding in render pipeline",
        graph=graph, session=turns, budget_tokens=1500, hops=2,
    )
    assert "markdown" in pkt
    assert pkt["stats"]["total_used"] <= 1500 + 200  # generous slack
    assert pkt["stats"]["graph_nodes"] > 0
    assert pkt["stats"]["session_kept"] >= 1
    # relevant subgraph should mention voice/audio
    blob = " ".join(n["name"] for n in pkt["graph"]["nodes"]).lower()
    assert "voice" in blob or "audio" in blob or "pipeline" in blob
