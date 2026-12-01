"""Bonus — GraphRAG Global Summaries (Edge et al., 2024) via Louvain communities.

    python -m kb.global_rag --build          # detect Louvain communities + summarize each
    python -m kb.global_rag --eval           # evaluate on aggregation questions (q07, q21)
    python -m kb.global_rag "What features require third-party libraries?"

Offline:
  1. Project non-structural graph edges to an undirected graph.
  2. Partition with `networkx.community.louvain_communities`.
  3. Summarize each community once (MODEL_FAST), preserving API names, defaults, limits, and [slug] sources.

Online (Map-Reduce):
  - Map: score and extract relevant points per community summary in parallel (MODEL_FAST).
  - Reduce: merge non-empty points into context and call shared `generate()` (MODEL_STRONG).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import networkx as nx

from . import config, llm
from .compile_wiki import _save_index_cost
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load as load_graph
from .graph_rag import SKIP_RELATIONS, _label

COMMUNITIES_FILE = config.OUT / "community_summaries.json"

COMMUNITY_SYSTEM = """You summarize one thematic community from the Graph Nexus SDK knowledge graph.
Using ONLY the provided graph facts and page excerpts, write a concise, information-dense summary
(200-350 words) capturing:
1. Main components, features, and API methods in this community.
2. Exact requirements, defaults, incompatibilities, limitations, and enumerated lists (e.g. supported/unsupported items).
3. Every claim MUST retain its source slug in square brackets, e.g. [graph-nexus-features-graph-centrality].
Do not invent facts outside the provided evidence."""

MAP_SYSTEM = """You are the MAP step of GraphRAG Global Search.
Given a user question and ONE community summary, extract only the key points relevant to the question.
Reply with one JSON object and nothing else:
{"score": <integer 0-10, 0 if irrelevant>, "points": "<bullet list with [slug] citations, empty if score=0>"}"""


def build_communities(g: nx.MultiDiGraph | None = None, seed: int = 42, min_size: int = 3) -> list[dict]:
    """Run Louvain community detection on the non-structural subgraph and summarize each community."""
    g = g or load_graph()
    ug = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") not in SKIP_RELATIONS:
            ug.add_edge(u, v)

    raw_comms = sorted(nx.community.louvain_communities(ug, seed=seed), key=len, reverse=True)
    comms = [sorted(c) for c in raw_comms if len(c) >= min_size]
    pages_by_slug = {p["slug"]: p for p in load_pages()}

    if COMMUNITIES_FILE.exists():
        cached = json.loads(COMMUNITIES_FILE.read_text(encoding="utf-8"))
        if len(cached) == len(comms):
            return cached

    def _summarize(item: tuple[int, list[str]]) -> dict:
        cid, nodes = item
        node_set = set(nodes)
        page_slugs = sorted(n[5:] for n in nodes if n.startswith("page:") and n[5:] in pages_by_slug)

        llm_facts = []
        other_facts = []
        for u, v, d in g.edges(data=True):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if u in node_set and v in node_set:
                line = f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)} [{d.get('source', '')}]"
                if d.get("layer") == "llm" and d.get("evidence"):
                    llm_facts.append(f"{line} \"{d['evidence']}\"")
                else:
                    other_facts.append(line)

        excerpts = []
        for slug in page_slugs[:8]:
            p = pages_by_slug[slug]
            excerpts.append(f"[{slug}] {p['title']}\n{p['markdown'][:900]}")

        prompt = (
            f"Community {cid} ({len(nodes)} nodes, {len(page_slugs)} pages: {', '.join(page_slugs)})\n\n"
            f"Semantic facts:\n" + ("\n".join(llm_facts[:35]) or "(none)") + "\n\n"
            f"Other links:\n" + ("\n".join(other_facts[:20]) or "(none)") + "\n\n"
            f"Page excerpts:\n" + ("\n\n".join(excerpts) or "(none)")
        )
        summary = llm.chat(prompt, system=COMMUNITY_SYSTEM, tier="fast", max_tokens=700).strip()
        return {"id": cid, "size": len(nodes), "pages": page_slugs, "summary": summary}

    llm.reset_usage()
    items = list(enumerate(comms))
    results = llm.pmap(_summarize, items)
    COMMUNITIES_FILE.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    u = llm.reset_usage()
    if u.calls:
        _save_index_cost("global_communities", {
            "communities": len(results),
            "calls": u.calls,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "llm_seconds": round(u.seconds, 1),
            "cost_usd": round(u.cost_usd(), 4),
        })
    return results


def _map_community(args: tuple[str, dict]) -> dict:
    question, comm = args
    prompt = f"Question: {question}\n\nCommunity {comm['id']} summary:\n{comm['summary']}"
    raw = llm.chat(prompt, system=MAP_SYSTEM, tier="fast", max_tokens=350)
    data = llm.parse_json(raw, default={})
    if not isinstance(data, dict):
        data = {}
    try:
        score = int(float(data.get("score", 0)))
    except (TypeError, ValueError):
        score = 0
    return {"id": comm["id"], "score": score, "points": str(data.get("points") or "").strip(), "pages": comm["pages"]}


def global_answer(question: str, top_m: int = 5) -> dict:
    """Answer using Global Search map-reduce across Louvain community summaries."""
    comms = build_communities()
    mapped = llm.pmap(_map_community, [(question, c) for c in comms])
    relevant = sorted((m for m in mapped if m["score"] > 0 and m["points"]), key=lambda m: -m["score"])[:top_m]
    if not relevant:
        relevant = [{"id": c["id"], "score": 1, "points": c["summary"], "pages": c["pages"]} for c in comms[:2]]

    context = "\n\n".join(f"[Community {r['id']}, relevance={r['score']}]\n{r['points']}" for r in relevant)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    if not cited:
        cited = [s for r in relevant for s in r["pages"]]
    pages = list(dict.fromkeys(cited))
    return {
        "answer": generate(question, context),
        "pages": pages,
        "communities_used": [r["id"] for r in relevant],
        "context_tokens": llm.approx_tokens(context),
    }


def eval_aggregation() -> list[dict]:
    """Run and grade Global Search on all `aggregation` questions in data/questions.json."""
    from .benchmark import load_questions, run_one
    agg_qs = [q for q in load_questions() if q["type"] == "aggregation"]
    rows = []
    for q in agg_qs:
        row = run_one("global", global_answer, q)
        rows.append(row)
        print(f"  {row['id']} score={row['score']} recall={row['recall']} calls={row['calls']} "
              f"cost=${row['cost_usd']:.4f} | {row['reason']}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true", help="build community summaries")
    ap.add_argument("--eval", action="store_true", help="evaluate on aggregation questions")
    args = ap.parse_args()
    if args.build:
        comms = build_communities()
        print(f"Built {len(comms)} community summaries -> {COMMUNITIES_FILE}")
    elif args.eval:
        rows = eval_aggregation()
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        q = " ".join(args.question) or "Which centrality measures use link direction?"
        out = global_answer(q)
        print(out["answer"], "\n\ncommunities:", out["communities_used"], "| pages:", out["pages"])
