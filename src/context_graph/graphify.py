"""
context_graph.graphify — a "Graphify-style" knowledge-graph builder.

Parses a Python source tree with the stdlib ``ast`` module and produces a
language-agnostic *semantic knowledge graph*:

  nodes   = modules / classes / functions / methods / imports / concepts
  edges   = imports, inherits, calls (best-effort), orchestrates, uses, part-of

The graph is the high-level "map" of a codebase.  It is deliberately
approximate (call resolution is name-based, not a precise CFG), which is what
makes it cheap to build and refresh — exactly the property an agent's
*build context* needs when the raw transcript has ballooned.

Pure standard library (ast, os, re, json, glob, dataclasses, collections) so
it runs under any Python 3.10+ interpreter with no third-party deps.
"""

from __future__ import annotations

import ast
import glob
import json
import os
import re
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SKIP_DIRS = {
    "__pycache__", ".git", "node_modules", ".next", ".venv", "venv",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "render_output",
    "stock_cache", ".trash", "dist", "build",
}

# Curated topological overlay for this project's multi-agent pipeline.  These
# edges are the "meaning" that a pure import graph does not capture (e.g. the
# Director *orchestrates* the workers, rather than merely importing them).
# Keyed by node name; applied after the AST walk so it stays a thin overlay.
CURATED_ORCHESTRATES: Dict[str, List[str]] = {
    "DirectorAgent": [
        "ScriptwriterAgent", "VoiceDirectorAgent", "ImageGeneratorAgent",
        "MediaGenerationEngine", "compile_final_video",
    ],
    "ScriptOrchestrator": ["ScriptwriterAgent"],
    "SlideBatchProcessor": ["VoiceDirectorAgent"],
}

# Curated "uses/implements" contract bindings (the strongly-typed contracts that
# flow between agents in this topology).
CURATED_USES: Dict[str, List[str]] = {
    "DirectorAgent": [
        "ScriptContract", "VoiceContract", "ImageContract",
        "PersonaIdentityContract",
    ],
    "ScriptwriterAgent": ["ScriptContract", "PersonaIdentityContract"],
    "VoiceDirectorAgent": ["VoiceContract", "ScriptContract", "PersonaIdentityContract"],
    "ImageGeneratorAgent": ["ImageContract", "ScriptContract", "PersonaIdentityContract"],
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class GraphNode:
    """A node in the knowledge graph."""
    id: str
    kind: str                      # module | class | function | method | import | concept
    name: str
    path: str = ""                 # file path (relative to project root) for code nodes
    line: int = 0
    doc: str = ""                  # docstring / concept text (truncated)
    labels: List[str] = field(default_factory=list)
    token_estimate: int = 0        # rough cost (chars/4)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GraphNode":
        return cls(**{k: d.get(k, "") for k in
                      ("id", "kind", "name", "path", "line", "doc", "labels", "token_estimate")})


@dataclass
class GraphEdge:
    """A directed edge in the knowledge graph."""
    src: str
    dst: str
    relation: str                  # imports | inherits | calls | orchestrates | uses | part-of | cites
    confidence: float = 1.0        # 1.0 = definite (AST), <1 = heuristic
    line: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GraphEdge":
        return cls(
            src=d["src"], dst=d["dst"], relation=d.get("relation", ""),
            confidence=d.get("confidence", 1.0), line=d.get("line", 0),
        )


def _tokens(text: str) -> int:
    """Rough token estimate: 1 token ~= 4 chars."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------

class KnowledgeGraph:
    """Directed multi-edge graph with a relevance-scored subgraph query."""

    def __init__(self, meta: Optional[Dict[str, Any]] = None) -> None:
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
        self.meta: Dict[str, Any] = meta or {}
        self._adj: Dict[str, List[GraphEdge]] = {}

    # -- construction ------------------------------------------------------
    def add_node(self, node: GraphNode) -> GraphNode:
        self.nodes[node.id] = node
        self._adj.setdefault(node.id, [])
        return node

    def add_edge(self, src: str, dst: str, relation: str,
                 confidence: float = 1.0, line: int = 0) -> None:
        # only material edges (both endpoints present) get wired into adjacency
        if src in self.nodes and dst in self.nodes:
            self._adj.setdefault(src, []).append(
                GraphEdge(src, dst, relation, confidence, line))
        self.edges.append(GraphEdge(src, dst, relation, confidence, line))

    # -- queries -----------------------------------------------------------
    def outgoing(self, node_id: str) -> List[GraphEdge]:
        return self._adj.get(node_id, [])

    def incoming(self, node_id: str) -> List[GraphEdge]:
        return [e for e in self.edges if e.dst == node_id]

    def degree(self, node_id: str) -> int:
        return len(self.outgoing(node_id)) + len(self.incoming(node_id))

    def find(self, predicate) -> List[str]:
        return [nid for nid, n in self.nodes.items() if predicate(n)]

    def subgraph(self, ids: Set[str]) -> "KnowledgeGraph":
        """Return a new graph restricted to the given node ids + internal edges."""
        sub = KnowledgeGraph(meta=dict(self.meta))
        for nid in ids:
            sub.add_node(self.nodes[nid])
        for e in self.edges:
            if e.src in ids and e.dst in ids:
                sub.add_edge(e.src, e.dst, e.relation, e.confidence, e.line)
        return sub

    # -- relevance scoring -------------------------------------------------
    def _node_score(self, node: GraphNode, terms: Set[str]) -> float:
        hay = " ".join([node.name, node.doc, " ".join(node.labels), node.kind]).lower()
        score = 0.0
        for t in terms:
            if t and t in hay:
                score += 3.0 if t in node.name.lower() else 1.0
        # structural importance: well-connected nodes are worth surfacing
        score += 0.1 * min(self.degree(node.id), 12)
        return score

    def retrieve(self, query: str, budget_tokens: int = 4000,
                 hops: int = 2, expand: bool = True) -> Dict[str, Any]:
        """
        Retrieve a relevance-ranked subgraph for ``query`` within a token budget.

        1. Score every node against the query's terms.
        2. Seed with the top-scoring nodes; BFS-expand over ``hops`` of edges,
           carrying the highest-scoring neighbours first.
        3. Add nodes greedily until ``budget_tokens`` is exhausted.
        Returns a dict: {nodes:[GraphNode dicts], edges:[...], budget, used,
        truncated, ranking:[(node_id, score)]}.
        """
        terms = self._terms(query)
        scored = [(n, self._node_score(n, terms)) for n in self.nodes.values()]
        scored.sort(key=lambda x: (-x[1], x[0].id))

        seed = [s[0].id for s in scored if s[1] > 0][:12]

        selected: Set[str] = set()
        budget_used = 0
        truncated = False

        # 1) greedy core: take highest-scoring nodes until near budget
        for node, sc in scored:
            if sc <= 0:
                break
            cost = node.token_estimate
            if budget_used + cost > budget_tokens:
                truncated = True
                break
            selected.add(node.id)
            budget_used += cost

        # 2) BFS expansion over the seed set, depth-limited, within budget
        if expand and seed:
            frontier = deque(seed)
            seen_depth: Dict[str, int] = {s: 0 for s in seed}
            while frontier:
                cur = frontier.popleft()
                d = seen_depth[cur]
                if d >= hops:
                    continue
                for e in sorted(self.outgoing(cur),
                                key=lambda x: (-x.confidence, x.dst)):
                    if e.dst in selected:
                        continue
                    cost = self.nodes[e.dst].token_estimate
                    if budget_used + cost > budget_tokens:
                        truncated = True
                        continue
                    selected.add(e.dst)
                    budget_used += cost
                    if e.dst not in seen_depth:
                        seen_depth[e.dst] = d + 1
                        frontier.append(e.dst)

        sub = self.subgraph(selected)
        ranking = [(node.id, sc) for node, sc in scored][:40]
        return {
            "nodes": [n.to_dict() for n in sub.nodes.values()],
            "edges": [e.to_dict() for e in sub.edges],
            "budget": budget_tokens,
            "used": budget_used,
            "truncated": truncated,
            "ranking": ranking,
        }

    @staticmethod
    def _terms(query: str) -> Set[str]:
        toks = re.split(r"[\s.,;:()\-]+", query.lower())
        stop = {"the", "a", "an", "to", "of", "in", "for", "and", "or",
                "is", "are", "with", "how", "what", "on", "at"}
        return {t for t in toks if t and t not in stop}

    # -- serialization -----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "meta": self.meta,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KnowledgeGraph":
        g = cls(meta=d.get("meta", {}))
        for nd in d.get("nodes", []):
            g.add_node(GraphNode.from_dict(nd))
        for ed in d.get("edges", []):
            g.add_edge(ed["src"], ed["dst"], ed.get("relation", ""),
                       ed.get("confidence", 1.0), ed.get("line", 0))
        return g

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def stats(self) -> Dict[str, Any]:
        kinds: Dict[str, int] = {}
        rels: Dict[str, int] = {}
        total = 0
        for n in self.nodes.values():
            kinds[n.kind] = kinds.get(n.kind, 0) + 1
            total += n.token_estimate
        for e in self.edges:
            rels[e.relation] = rels.get(e.relation, 0) + 1
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "node_kinds": kinds,
            "edge_relations": rels,
            "total_token_estimate": total,
            "meta": self.meta,
        }


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _relpath(root: str, path: str) -> str:
    return os.path.relpath(path, root)


def _iter_py_files(root: str, include_dirs: Optional[List[str]] = None) -> List[str]:
    patterns = ["**/*.py"]
    found: Set[str] = set()
    for pat in patterns:
        for p in glob.glob(os.path.join(root, pat), recursive=True):
            rel = _relpath(root, p)
            if any(s in rel.split(os.sep) or s in rel.split("/") for s in SKIP_DIRS):
                continue
            if include_dirs and not any(rel.startswith(d.rstrip("/")) for d in include_dirs):
                continue
            found.add(os.path.abspath(p))
    return sorted(found)


def _truncate(s: str, n: int = 280) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"


def _build_module_nodes(path: str, root: str, g: KnowledgeGraph,
                        include_dirs: Optional[List[str]]) -> Tuple[Set[str], Set[str]]:
    """Parse one Python file, return (defined_names, imported_module_paths)."""
    rel = _relpath(root, path)
    try:
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src, filename=rel)
    except (SyntaxError, UnicodeDecodeError):
        return set(), set()

    module_id = f"module::{rel}"
    mod = GraphNode(
        id=module_id, kind="module", name=rel, path=rel,
        doc=_truncate(ast.get_docstring(tree) or ""),
        labels=["module"],
    )
    mod.token_estimate = _tokens(rel + " " + mod.doc)
    g.add_node(mod)

    defined: Set[str] = set()
    imported_mods: Set[str] = set()

    # top-level class/function names + nested methods
    class_names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fid = f"{module_id}::{node.name}"
            fn = GraphNode(
                id=fid, kind="function", name=node.name, path=rel, line=node.lineno,
                doc=_truncate(ast.get_docstring(node) or ""),
                labels=[rel],
            )
            fn.token_estimate = _tokens(node.name + " " + fn.doc)
            g.add_node(fn)
            g.add_edge(module_id, fid, "part-of", 1.0, node.lineno)
            defined.add(node.name)
        elif isinstance(node, ast.ClassDef):
            cid = f"{module_id}::{node.name}"
            cls = GraphNode(
                id=cid, kind="class", name=node.name, path=rel, line=node.lineno,
                doc=_truncate(ast.get_docstring(node) or ""),
                labels=[rel],
            )
            cls.token_estimate = _tokens(node.name + " " + cls.doc)
            g.add_node(cls)
            g.add_edge(module_id, cid, "part-of", 1.0, node.lineno)
            class_names.add(node.name)
            defined.add(node.name)
            # bases -> inherits edges
            for base in node.bases:
                bname = _name_of(base)
                if bname:
                    g.add_edge(cid, f"class::{bname}", "inherits", 1.0, node.lineno)
            # methods
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    mid = f"{cid}::{item.name}"
                    m = GraphNode(
                        id=mid, kind="method", name=item.name, path=rel,
                        line=item.lineno,
                        doc=_truncate(ast.get_docstring(item) or ""),
                        labels=[rel, node.name],
                    )
                    m.token_estimate = _tokens(item.name + " " + m.doc)
                    g.add_node(m)
                    g.add_edge(cid, mid, "part-of", 1.0, item.lineno)
                    defined.add(item.name)

    # imports -- record the module strings; _link_imports resolves them to the
    # real module nodes later (never add dangling import edges here).
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                mod = "." * node.level + (mod or "")
            imported_mods.add(mod)

    return defined, imported_mods


def _name_of(expr: ast.AST) -> Optional[str]:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Subscript):
        return _name_of(expr.value)
    return None


def _norm_import(name: str) -> str:
    """Normalize a dotted import into a relative-style path key (best effort)."""
    parts = name.strip(".").split(".")
    return ".".join(parts) if parts else name


def _apply_curated_overlay(g: KnowledgeGraph) -> int:
    """Wire the curated orchestrates/uses edges for the known agent topology.

    Resolves names to the *first* matching node so the overlay is robust to the
    exact module a class lives in.  Returns the number of edges added.
    """
    by_name: Dict[str, List[str]] = {}
    for nid, n in g.nodes.items():
        by_name.setdefault(n.name, []).append(nid)

    added = 0

    def resolve(name: str) -> Optional[str]:
        cands = by_name.get(name)
        if not cands:
            return None
        # prefer classes/functions over modules
        cands.sort(key=lambda nid: (0 if g.nodes[nid].kind in ("class", "function") else 1, nid))
        return cands[0]

    for src_name, dsts in CURATED_ORCHESTRATES.items():
        s = resolve(src_name)
        if not s:
            continue
        for d in dsts:
            t = resolve(d)
            if t and t != s:
                g.add_edge(s, t, "orchestrates", 0.95)
                added += 1
    for src_name, dsts in CURATED_USES.items():
        s = resolve(src_name)
        if not s:
            continue
        for d in dsts:
            t = resolve(d)
            if t and t != s:
                g.add_edge(s, t, "uses", 0.9)
                added += 1
    return added


def _link_imports(g: KnowledgeGraph, root: str,
                  per_module_imports: Dict[str, Set[str]]) -> int:
    """Turn recorded import module-strings into edges between real module nodes.

    Matches recorded import strings against the set of module node paths so the
    graph connects actual files rather than dangling import targets. Resolves
    absolute prefixes, same-package bare imports (``from director import X``
    inside ``src/agents/``), and relative imports (``from .foo import X``).
    """
    module_paths = {n.path: n.id for n in g.nodes.values() if n.kind == "module"}
    # path-by-name-index: last path segment (sans .py) -> [ids]
    by_leaf: Dict[str, List[str]] = {}
    for pth, nid in module_paths.items():
        leaf = pth.replace("\\", "/").split("/")[-1]
        if leaf.endswith(".py"):
            leaf = leaf[:-3]
        if leaf == "__init__":
            continue
        by_leaf.setdefault(leaf, []).append(nid)
    added = 0
    for mod_id, imports in per_module_imports.items():
        if mod_id not in g.nodes:
            continue
        pkg = _importer_package(mod_id, module_paths)
        for imp in imports:
            best = _resolve_import(imp, module_paths, by_leaf, pkg)
            if best and best != mod_id:
                g.add_edge(mod_id, best, "imports", 0.8)
                added += 1
    return added


def _importer_package(mod_id: str,
                      module_paths: Dict[str, str]) -> List[str]:
    """Return the package path-parts of the module named by ``mod_id``.

    ``module::src/agents/__init__.py`` -> ["src", "agents"];
    ``module::src/agents/director.py`` -> ["src", "agents"].
    """
    pth = mod_id[len("module::"):] if mod_id.startswith("module::") else mod_id
    parts = pth.replace("\\", "/").split("/")
    parts = [p for p in parts if p]
    if parts:
        last = parts[-1]
        if last.endswith(".py"):
            parts[-1] = last[:-3]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        else:
            parts = parts[:-1]
    return parts


def _resolve_import(imp: str, module_paths: Dict[str, str],
                    by_leaf: Dict[str, List[str]],
                    pkg: List[str]) -> Optional[str]:
    raw = imp.lstrip(".")
    rel = imp.startswith(".")
    parts = raw.split(".")
    head = parts[0] if parts else raw
    level = len(imp) - len(raw)   # number of leading dots

    # 1. same-package resolution for relative imports and bare single-segment
    #    names (``from director import X`` / ``from .foo import X``).
    #    Fully-qualified absolute imports (``from src.agents.director ...``)
    #    fall through to branch 2 instead.
    if rel or len(parts) == 1:
        if rel:
            cand_pkg = pkg[:max(level - 1, 0)]   # "..foo" -> parent, ".foo" -> pkg
        elif pkg:
            cand_pkg = pkg
        else:
            cand_pkg = []
        candidate = cand_pkg + [head]
        for depth in range(len(candidate), 0, -1):
            for pth, nid in module_paths.items():
                pth_parts = pth.replace("\\", "/").split("/")
                if pth_parts[-1].endswith(".py"):
                    pth_parts = pth_parts[:-1]
                if pth_parts == candidate[:depth]:
                    return nid
        # fall back to leaf-name match (ambiguous: pick first, deterministic)
        hits = by_leaf.get(head)
        if hits:
            return sorted(hits)[0]
        return None

    # 2. absolute dotted prefix match (prefer deepest)
    for depth in range(len(parts), 0, -1):
        for pth, nid in module_paths.items():
            pth_parts = pth.replace("\\", "/").split("/")
            if pth_parts[-1].endswith(".py"):
                pth_parts = pth_parts[:-1]
            if pth_parts == parts[:depth]:
                return nid
    return None


def _add_concept_nodes(g: KnowledgeGraph, docs_root: str,
                       concept_dirs: Optional[List[str]] = None) -> int:
    """Extract concept nodes from markdown headings in docs/ + .gsd/ etc."""
    concept_dirs = concept_dirs or ["docs", ".gsd"]
    added = 0
    for cdir in concept_dirs:
        for md in glob.glob(os.path.join(docs_root, cdir, "**", "*.md"), recursive=True):
            if any(s in md.split(os.sep) or s in md.split("/") for s in SKIP_DIRS):
                continue
            rel = _relpath(docs_root, md)
            try:
                with open(md, encoding="utf-8") as fh:
                    text = fh.read()
            except UnicodeDecodeError:
                continue
            for line in text.splitlines():
                m = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
                if not m:
                    continue
                heading = m.group(2).strip()
                # the heading itself is a concept node
                for term in _concept_terms(heading):
                    cid = f"concept::{_slug(rel)}::{_slug(term)}"
                    if cid in g.nodes:
                        continue
                    n = GraphNode(id=cid, kind="concept", name=term, path=rel,
                                  labels=["concept", _slug(rel)],
                                  doc=_truncate(term))
                    n.token_estimate = _tokens(term)
                    g.add_node(n)
                    added += 1
    return added


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _concept_terms(heading: str) -> List[str]:
    """Concept terms from a markdown heading: the cleaned heading text plus any
    ``**bold**`` sub-terms it contains."""
    terms: List[str] = []
    plain = re.sub(r"[*_`#]", "", heading).strip()
    if len(plain) >= 3:
        terms.append(plain)
    for b in re.findall(r"\*\*([^*]+)\*\*", heading):
        b = b.strip()
        if len(b) >= 3:
            terms.append(b)
    # de-duplicate, preserve order
    seen: set = set()
    out = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def build_graph(root: str, out: Optional[str] = None,
                include_dirs: Optional[List[str]] = None,
                concept_dirs: Optional[List[str]] = None,
                curated: bool = True, link_imports: bool = True,
                verbose: bool = False) -> KnowledgeGraph:
    """
    Build a knowledge graph for the Python source tree at ``root``.

    ``include_dirs`` limits the AST walk to subdirs (e.g. ``["src"]``).
    ``concept_dirs`` are scanned for markdown headings -> concept nodes.
    Returns the populated :class:`KnowledgeGraph` (and saves JSON to ``out``).
    """
    root = os.path.abspath(root)
    g = KnowledgeGraph(meta={"root": root, "include_dirs": include_dirs or []})

    py_files = _iter_py_files(root, include_dirs)
    per_module_imports: Dict[str, Set[str]] = {}

    for pf in py_files:
        rel = _relpath(root, pf)
        mod_id = f"module::{rel}"
        _, imports = _build_module_nodes(pf, root, g, include_dirs)
        per_module_imports[mod_id] = imports
        if verbose:
            print(f"[graphify] {rel}: {len(g.nodes)} nodes so far")

    if link_imports:
        added = _link_imports(g, root, per_module_imports)
        if verbose:
            print(f"[graphify] linked {added} inter-module import edges")

    if curated:
        added = _apply_curated_overlay(g)
        if verbose:
            print(f"[graphify] added {added} curated topology edges")

    added = _add_concept_nodes(g, root, concept_dirs)
    if verbose:
        print(f"[graphify] added {added} concept nodes")

    if out:
        g.save(out)
        if verbose:
            print(f"[graphify] saved graph -> {out}")
    return g


def build_concept_only(root: str, concept_dirs: Optional[List[str]] = None,
                       out: Optional[str] = None) -> KnowledgeGraph:
    """Lightweight build: concept nodes from docs only (no AST walk)."""
    root = os.path.abspath(root)
    g = KnowledgeGraph(meta={"root": root, "mode": "concept-only"})
    _add_concept_nodes(g, root, concept_dirs)
    if out:
        g.save(out)
    return g
