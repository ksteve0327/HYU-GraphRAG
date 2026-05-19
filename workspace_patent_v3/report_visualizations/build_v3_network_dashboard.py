#!/usr/bin/env python3
"""Build interactive v3 GraphRAG network visualizations.

The dashboard follows the v2 report's network split:
- core entity network
- organization-technology network
- IPC/CPC network
- technology-only network
- applicant-only portfolio network
- community hierarchy network
- bridge entity table
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
VIS_DIR = ROOT / "report_visualizations"
DATA_PATH = VIS_DIR / "graphrag_v3_network_data.json"
HTML_PATH = VIS_DIR / "graphrag_v3_network_dashboard.html"

TYPE_COLORS = {
    "ORGANIZATION": "#ec4899",
    "TECHNOLOGY": "#10b981",
    "COMPONENT": "#3b82f6",
    "PROCESS": "#8b5cf6",
    "PRODUCT": "#ef4444",
    "APPLICATION": "#06b6d4",
    "PATENT_CLASS": "#f59e0b",
    "MATERIAL": "#84cc16",
    "GEO": "#f97316",
    "PERSON": "#6366f1",
    "COMMUNITY_L0": "#003478",
    "COMMUNITY_L1": "#00A5E5",
    "COMMUNITY_L2": "#C8102E",
    "OTHER": "#64748b",
}

GENERIC_TITLES = {
    "AI",
    "DATA",
    "DEVICE",
    "SYSTEM",
    "METHOD",
    "APPARATUS",
    "PROCESS",
    "PROCESSING",
    "SEMICONDUCTOR",
    "COMPUTER",
    "PROGRAM",
    "INFORMATION",
    "MODULE",
    "UNIT",
    "FIRST",
    "SECOND",
    "THIRD",
    "OUTPUT",
    "INPUT",
    "SIGNAL",
    "VALUE",
    "MODEL",
}

TECH_TYPES = {"TECHNOLOGY", "COMPONENT", "PROCESS", "PRODUCT", "APPLICATION"}
NETWORK_TYPES = TECH_TYPES | {"ORGANIZATION", "PATENT_CLASS", "MATERIAL", "GEO"}


def clean(value: Any, default: str = "UNKNOWN") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text and text not in {"nan", "None", "NaN", "-"} else default


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    return [value]


def is_mid_sub_code(title: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2,3}", title))


def is_ipc_or_cpc(title: str) -> bool:
    text = title.upper()
    return bool(re.match(r"^[A-HY]\d{2}[A-Z]-?\d", text) or re.match(r"^[A-HY]\d{2}[A-Z]-0\d", text))


def keep_title(title: str) -> bool:
    text = clean(title).upper()
    return text not in GENERIC_TITLES and not is_mid_sub_code(text)


def build_entity_lookup(entities: pd.DataFrame) -> dict[str, dict[str, Any]]:
    work = entities.copy()
    work["title"] = work["title"].map(lambda x: clean(x).upper())
    work["type"] = work["type"].map(lambda x: clean(x, "OTHER").upper())
    grouped = (
        work.groupby("title", as_index=False)
        .agg(
            type=("type", lambda s: s.value_counts().index[0]),
            degree=("degree", "max"),
            frequency=("frequency", "sum"),
            description=("description", lambda s: clean(next(iter(s), ""))),
        )
    )
    return {
        row.title: {
            "id": row.title,
            "title": row.title,
            "type": row.type,
            "degree": int(row.degree or 0),
            "frequency": int(row.frequency or 0),
            "description": clean(row.description, ""),
        }
        for row in grouped.itertuples(index=False)
    }


def network_from_edges(
    name: str,
    relationships: pd.DataFrame,
    lookup: dict[str, dict[str, Any]],
    edge_filter,
    *,
    node_limit: int,
    edge_limit: int,
) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    for row in relationships.sort_values(["weight", "combined_degree"], ascending=[False, False]).itertuples(index=False):
        source = clean(row.source).upper()
        target = clean(row.target).upper()
        if source == target or source not in lookup or target not in lookup:
            continue
        source_meta = lookup[source]
        target_meta = lookup[target]
        if not edge_filter(source_meta, target_meta, row):
            continue
        new_nodes = int(source not in nodes) + int(target not in nodes)
        if len(nodes) + new_nodes > node_limit:
            continue
        nodes[source] = source_meta.copy()
        nodes[target] = target_meta.copy()
        edges.append(
            {
                "source": source,
                "target": target,
                "weight": float(row.weight or 1),
                "description": clean(getattr(row, "description", ""), ""),
            }
        )
        if len(edges) >= edge_limit:
            break
    return finalize_network(name, list(nodes.values()), edges)


def finalize_network(name: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, Any]:
    graph = nx.Graph()
    for node in nodes:
        graph.add_node(node["id"])
    for edge in edges:
        graph.add_edge(edge["source"], edge["target"], weight=max(float(edge.get("weight", 1)), 1.0))
    if graph.number_of_nodes():
        k = 1.2 / math.sqrt(max(graph.number_of_nodes(), 1))
        pos = nx.spring_layout(graph, seed=42, k=k, iterations=180, weight="weight")
    else:
        pos = {}
    node_degree = dict(graph.degree())
    out_nodes = []
    for node in nodes:
        x, y = pos.get(node["id"], (0.0, 0.0))
        degree = int(node.get("degree") or node_degree.get(node["id"], 0))
        out_nodes.append(
            {
                **node,
                "x": round(float(x), 5),
                "y": round(float(y), 5),
                "network_degree": int(node_degree.get(node["id"], 0)),
                "size": max(8, min(34, 6 + math.sqrt(max(degree, 1)) * 1.25)),
                "color": TYPE_COLORS.get(node.get("type", "OTHER"), TYPE_COLORS["OTHER"]),
            }
        )
    return {"name": name, "nodes": out_nodes, "links": edges}


def build_applicant_network(
    relationships: pd.DataFrame,
    lookup: dict[str, dict[str, Any]],
    *,
    org_limit: int = 38,
    edge_limit: int = 160,
) -> dict[str, Any]:
    org_tech: defaultdict[str, dict[str, float]] = defaultdict(dict)
    for row in relationships.itertuples(index=False):
        source = clean(row.source).upper()
        target = clean(row.target).upper()
        if source not in lookup or target not in lookup:
            continue
        source_type = lookup[source]["type"]
        target_type = lookup[target]["type"]
        weight = float(row.weight or 1)
        if source_type == "ORGANIZATION" and target_type in TECH_TYPES and keep_title(target):
            org_tech[source][target] = max(org_tech[source].get(target, 0.0), weight)
        elif target_type == "ORGANIZATION" and source_type in TECH_TYPES and keep_title(source):
            org_tech[target][source] = max(org_tech[target].get(source, 0.0), weight)

    orgs = sorted(org_tech, key=lambda org: (lookup[org]["degree"], len(org_tech[org])), reverse=True)[:org_limit]
    org_set = set(orgs)
    edges: list[dict[str, Any]] = []
    for idx, a in enumerate(orgs):
        a_terms = set(org_tech[a])
        for b in orgs[idx + 1 :]:
            shared = a_terms & set(org_tech[b])
            if len(shared) < 2:
                continue
            score = sum(min(org_tech[a][term], org_tech[b][term]) for term in shared)
            edges.append(
                {
                    "source": a,
                    "target": b,
                    "weight": round(score, 2),
                    "description": f"{len(shared)} shared technology/product entities",
                }
            )
    edges = sorted(edges, key=lambda item: item["weight"], reverse=True)[:edge_limit]
    nodes = [lookup[org].copy() for org in orgs if org in org_set]
    return finalize_network("Applicant-only portfolio network", nodes, edges)


def build_bridge_entities(
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    communities: pd.DataFrame,
    lookup: dict[str, dict[str, Any]],
    limit: int = 35,
) -> list[dict[str, Any]]:
    id_to_title = dict(zip(entities["id"], entities["title"].map(lambda x: clean(x).upper()), strict=False))
    entity_to_l2: defaultdict[str, set[int]] = defaultdict(set)
    l2 = communities[communities["level"] == 2]
    for row in l2.itertuples(index=False):
        for entity_id in as_list(row.entity_ids):
            title = id_to_title.get(entity_id)
            if title and title in lookup:
                entity_to_l2[title].add(int(row.community))

    neighbors: defaultdict[str, set[str]] = defaultdict(set)
    for row in relationships.itertuples(index=False):
        source = clean(row.source).upper()
        target = clean(row.target).upper()
        if source in lookup and target in lookup:
            neighbors[source].add(target)
            neighbors[target].add(source)

    scored: list[dict[str, Any]] = []
    for title, meta in lookup.items():
        if not keep_title(title) or meta["type"] not in NETWORK_TYPES:
            continue
        neighbor_communities: set[int] = set()
        for neighbor in neighbors.get(title, set()):
            neighbor_communities |= entity_to_l2.get(neighbor, set())
        own_communities = entity_to_l2.get(title, set())
        score = len(neighbor_communities - own_communities)
        if score <= 0:
            continue
        scored.append(
            {
                "id": title,
                "type": meta["type"],
                "bridgeScore": score,
                "degree": int(meta.get("degree", 0)),
                "frequency": int(meta.get("frequency", 0)),
                "color": TYPE_COLORS.get(meta["type"], TYPE_COLORS["OTHER"]),
            }
        )
    return sorted(scored, key=lambda item: (item["bridgeScore"], item["degree"]), reverse=True)[:limit]


def build_community_hierarchy(communities: pd.DataFrame, reports: pd.DataFrame) -> dict[str, Any]:
    report_lookup = {
        (int(row.community), int(row.level)): {
            "title": clean(row.title, f"Community {row.community}"),
            "rank": float(row.rank or 0),
            "summary": clean(row.summary, ""),
        }
        for row in reports.itertuples(index=False)
    }
    comm_lookup = {int(row.community): row for row in communities.itertuples(index=False)}
    top_l0 = communities[communities["level"] == 0].sort_values("size", ascending=False).head(8)
    selected: dict[int, Any] = {int(row.community): row for row in top_l0.itertuples(index=False)}
    links: list[dict[str, Any]] = []

    def add_children(parent_id: int, limit: int) -> list[int]:
        parent = comm_lookup.get(parent_id)
        if parent is None:
            return []
        child_ids = [int(child) for child in as_list(parent.children)]
        child_rows = [comm_lookup[child] for child in child_ids if child in comm_lookup]
        child_rows = sorted(child_rows, key=lambda row: int(row.size), reverse=True)[:limit]
        for child in child_rows:
            child_id = int(child.community)
            selected[child_id] = child
            links.append({"source": f"L{int(parent.level)}-{parent_id}", "target": f"L{int(child.level)}-{child_id}", "weight": int(child.size)})
        return [int(child.community) for child in child_rows]

    for l0 in list(selected):
        l1_children = add_children(l0, 5)
        for l1 in l1_children:
            add_children(l1, 3)

    nodes: list[dict[str, Any]] = []
    for community_id, row in selected.items():
        level = int(row.level)
        report = report_lookup.get((community_id, level), {})
        node_id = f"L{level}-{community_id}"
        nodes.append(
            {
                "id": node_id,
                "title": report.get("title", clean(row.title, f"Community {community_id}")),
                "type": f"COMMUNITY_L{level}" if level <= 2 else "OTHER",
                "degree": int(row.size),
                "frequency": int(row.size),
                "description": report.get("summary", ""),
            }
        )
    return finalize_network("Community hierarchy network", nodes, links)


def build_data() -> dict[str, Any]:
    entities = pd.read_parquet(OUTPUT_DIR / "entities.parquet")
    relationships = pd.read_parquet(OUTPUT_DIR / "relationships.parquet")
    communities = pd.read_parquet(OUTPUT_DIR / "communities.parquet")
    reports = pd.read_parquet(OUTPUT_DIR / "community_reports.parquet")
    lookup = build_entity_lookup(entities)

    def core_filter(a: dict[str, Any], b: dict[str, Any], _row: Any) -> bool:
        return keep_title(a["id"]) and keep_title(b["id"]) and a["type"] in NETWORK_TYPES and b["type"] in NETWORK_TYPES

    def org_tech_filter(a: dict[str, Any], b: dict[str, Any], _row: Any) -> bool:
        return (
            keep_title(a["id"])
            and keep_title(b["id"])
            and ((a["type"] == "ORGANIZATION" and b["type"] in TECH_TYPES) or (b["type"] == "ORGANIZATION" and a["type"] in TECH_TYPES))
        )

    def ipc_filter(a: dict[str, Any], b: dict[str, Any], _row: Any) -> bool:
        return (
            keep_title(a["id"])
            and keep_title(b["id"])
            and (is_ipc_or_cpc(a["id"]) or is_ipc_or_cpc(b["id"]))
            and (a["type"] == "PATENT_CLASS" or b["type"] == "PATENT_CLASS" or a["type"] in TECH_TYPES or b["type"] in TECH_TYPES)
        )

    def tech_filter(a: dict[str, Any], b: dict[str, Any], _row: Any) -> bool:
        return keep_title(a["id"]) and keep_title(b["id"]) and a["type"] in TECH_TYPES and b["type"] in TECH_TYPES

    networks = {
        "core": network_from_edges("Core entity network", relationships, lookup, core_filter, node_limit=95, edge_limit=230),
        "orgTech": network_from_edges("Organization-technology network", relationships, lookup, org_tech_filter, node_limit=110, edge_limit=220),
        "ipc": network_from_edges("IPC/CPC technology network", relationships, lookup, ipc_filter, node_limit=95, edge_limit=180),
        "technology": network_from_edges("Technology-only internal network", relationships, lookup, tech_filter, node_limit=100, edge_limit=220),
        "applicant": build_applicant_network(relationships, lookup),
        "community": build_community_hierarchy(communities, reports),
    }

    type_counts = Counter(clean(t, "OTHER").upper() for t in entities["type"])
    relationship_type_counts: Counter[str] = Counter()
    for row in relationships.itertuples(index=False):
        source = clean(row.source).upper()
        target = clean(row.target).upper()
        if source in lookup and target in lookup:
            pair = " - ".join(sorted([lookup[source]["type"], lookup[target]["type"]]))
            relationship_type_counts[pair] += 1

    bridge = build_bridge_entities(entities, relationships, communities, lookup)
    top_relationships = (
        relationships.sort_values(["weight", "combined_degree"], ascending=[False, False])
        .head(30)[["source", "target", "weight", "combined_degree", "description"]]
        .to_dict("records")
    )
    top_entities = sorted(
        [meta for title, meta in lookup.items() if keep_title(title) and meta["type"] in NETWORK_TYPES],
        key=lambda item: (item["degree"], item["frequency"]),
        reverse=True,
    )[:30]

    return {
        "stats": {
            "entities": int(len(entities)),
            "relationships": int(len(relationships)),
            "communities": int(len(communities)),
            "communityReports": int(len(reports)),
            "pureIpcCpc": int(sum(1 for title, meta in lookup.items() if meta["type"] == "PATENT_CLASS" and is_ipc_or_cpc(title))),
        },
        "typeDistribution": dict(type_counts.most_common()),
        "relationshipTypeDistribution": dict(relationship_type_counts.most_common(18)),
        "topEntities": top_entities,
        "topRelationships": top_relationships,
        "bridgeEntities": bridge,
        "networks": networks,
        "notes": {
            "filtering": "AA/AAD/AB처럼 중분류·소분류 코드만 있는 taxonomy entity와 DEVICE/METHOD/SYSTEM 같은 과도한 generic entity는 네트워크 표시에서 제외했다. IPC/CPC 코드는 유지했다.",
            "layout": "각 network는 weight 기반 spring layout으로 배치했으며, node size는 GraphRAG degree, edge width는 relationship weight를 반영한다.",
        },
    }


def write_dashboard(data: dict[str, Any]) -> None:
    payload = json.dumps(data, ensure_ascii=False)
    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI 시스템 반도체 GraphRAG v3 Network Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root {{
  --hyu-blue:#003478;
  --hyu-sky:#00A5E5;
  --hyu-red:#C8102E;
  --ink:#172033;
  --muted:#667085;
  --line:#d8e2f3;
  --soft:#f5f9ff;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:Pretendard, "Apple SD Gothic Neo", "Noto Sans KR", -apple-system, sans-serif; color:var(--ink); background:#fff; }}
header {{ padding:22px 28px; background:linear-gradient(135deg,var(--hyu-blue),#0b4e91 65%,var(--hyu-sky)); color:#fff; }}
h1 {{ margin:0; font-size:24px; letter-spacing:-.03em; }}
header p {{ margin:7px 0 0; color:#e8f3ff; font-size:13px; }}
.tabs {{ display:flex; gap:4px; padding:10px 16px; border-bottom:1px solid var(--line); background:#eef5ff; position:sticky; top:0; z-index:10; flex-wrap:wrap; }}
.tab {{ border:1px solid var(--line); background:#fff; color:var(--hyu-blue); border-radius:999px; padding:8px 13px; cursor:pointer; font-weight:800; font-size:12px; }}
.tab.active {{ background:var(--hyu-blue); color:#fff; border-color:var(--hyu-blue); }}
.panel {{ display:none; padding:18px; }}
.panel.active {{ display:block; }}
.cards {{ display:grid; grid-template-columns:repeat(5,minmax(120px,1fr)); gap:10px; margin-bottom:14px; }}
.card {{ border:1px solid var(--line); border-radius:15px; padding:13px; background:linear-gradient(180deg,#fff,var(--soft)); box-shadow:0 8px 22px rgba(0,52,120,.07); }}
.label {{ font-size:11px; color:var(--muted); }}
.value {{ font-size:23px; font-weight:900; color:var(--hyu-blue); margin-top:3px; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
.chart {{ min-height:620px; border:1px solid var(--line); border-radius:18px; background:#fff; padding:8px; }}
.chart.short {{ min-height:430px; }}
.note {{ padding:12px 14px; background:#f8fbff; border:1px solid var(--line); border-radius:14px; color:#344054; font-size:13px; line-height:1.55; margin:10px 0 14px; }}
.table-wrap {{ overflow:auto; max-height:680px; border:1px solid var(--line); border-radius:16px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }}
th,td {{ padding:9px 10px; border-bottom:1px solid #e8eef8; text-align:left; vertical-align:top; }}
th {{ background:var(--hyu-blue); color:#fff; position:sticky; top:0; }}
.legend {{ display:flex; flex-wrap:wrap; gap:10px; margin:8px 0 12px; }}
.legend span {{ display:inline-flex; align-items:center; gap:5px; font-size:12px; color:#475467; }}
.dot {{ width:10px; height:10px; border-radius:50%; display:inline-block; }}
@media(max-width:980px) {{ .cards,.grid2 {{ grid-template-columns:1fr; }} .chart {{ min-height:520px; }} }}
</style>
</head>
<body>
<header>
  <h1>AI 시스템 반도체 특허 GraphRAG v3 Network Dashboard</h1>
  <p>Core · Organization-Tech · IPC/CPC · Technology-only · Applicant-only · Community hierarchy · Bridge entities</p>
</header>
<div class="tabs" id="tabs"></div>
<main id="panels"></main>
<script>
const DATA = {payload};
const COLORS = {json.dumps(TYPE_COLORS, ensure_ascii=False)};
const PANELS = [
  ["overview", "개요"],
  ["core", "Core Network"],
  ["orgTech", "출원인-기술"],
  ["ipc", "IPC/CPC"],
  ["technology", "기술 내부"],
  ["applicant", "출원인"],
  ["community", "Community"],
  ["bridge", "Bridge"]
];
function fmt(n) {{ return Number(n || 0).toLocaleString(); }}
function showTab(idx) {{
  document.querySelectorAll(".tab").forEach((el,i)=>el.classList.toggle("active", i===idx));
  document.querySelectorAll(".panel").forEach((el,i)=>el.classList.toggle("active", i===idx));
  setTimeout(() => window.dispatchEvent(new Event("resize")), 80);
}}
function legend(types) {{
  return `<div class="legend">${{types.map(t => `<span><i class="dot" style="background:${{COLORS[t] || COLORS.OTHER}}"></i>${{t}}</span>`).join("")}}</div>`;
}}
function makeCards(items) {{
  return `<div class="cards">${{items.map(([label,value]) => `<div class="card"><div class="label">${{label}}</div><div class="value">${{value}}</div></div>`).join("")}}</div>`;
}}
function shortLabel(value, maxLen=22) {{
  const text = String(value || "");
  return text.length > maxLen ? text.slice(0, maxLen - 1) + "…" : text;
}}
function nodeLabel(n) {{
  const show = (n.network_degree || 0) >= 5 || (n.size || 0) >= 24 || (n.degree || 0) >= 450;
  return show ? shortLabel(n.id, 23) : "";
}}
function lineTrace(links, nodeMap) {{
  const x=[], y=[], text=[];
  for (const l of links) {{
    const a=nodeMap[l.source], b=nodeMap[l.target];
    if(!a || !b) continue;
    x.push(a.x, b.x, null);
    y.push(a.y, b.y, null);
    text.push(`${{l.source}} → ${{l.target}}<br>weight=${{l.weight}}`, `${{l.source}} → ${{l.target}}<br>weight=${{l.weight}}`, "");
  }}
  return {{type:"scatter", mode:"lines", x, y, text, hoverinfo:"skip", line:{{color:"rgba(0,52,120,.15)", width:1.05}}, showlegend:false}};
}}
function nodeTraces(nodes) {{
  const groups = {{}};
  for (const n of nodes) {{
    const t = n.type || "OTHER";
    if(!groups[t]) groups[t] = [];
    groups[t].push(n);
  }}
  return Object.entries(groups).map(([type, arr]) => ({{
    type:"scatter",
    mode:"markers+text",
    name:type,
    x:arr.map(n=>n.x),
    y:arr.map(n=>n.y),
    text:arr.map(n=>nodeLabel(n)),
    textposition:"top center",
    textfont:{{size:9, color:"#25324a"}},
    marker:{{
      size:arr.map(n=>n.size),
      color:COLORS[type] || COLORS.OTHER,
      opacity:.82,
      line:{{color:"#fff", width:1.8}}
    }},
    customdata:arr.map(n=>[n.id,n.type,n.degree,n.frequency,n.network_degree]),
    hovertemplate:"<b>%{{customdata[0]}}</b><br>type=%{{customdata[1]}}<br>GraphRAG degree=%{{customdata[2]}}<br>frequency=%{{customdata[3]}}<br>network degree=%{{customdata[4]}}<extra></extra>"
  }}));
}}
function drawNetwork(divId, net) {{
  const nodeMap = Object.fromEntries(net.nodes.map(n => [n.id, n]));
  const traces = [lineTrace(net.links, nodeMap), ...nodeTraces(net.nodes)];
  Plotly.newPlot(divId, traces, {{
    paper_bgcolor:"#fff",
    plot_bgcolor:"#fff",
    margin:{{l:20,r:20,t:20,b:20}},
    xaxis:{{visible:false}},
    yaxis:{{visible:false}},
    hovermode:"closest",
    legend:{{orientation:"h", y:-.05}},
    hoverlabel:{{bgcolor:"#ffffff", bordercolor:"#d8e2f3", align:"left", font:{{size:12, color:"#172033", family:"Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif"}}}},
    font:{{family:"Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif"}}
  }}, {{responsive:true, displaylogo:false}});
}}
function barChart(divId, obj, title, color) {{
  const entries = Object.entries(obj).slice(0, 18).reverse();
  Plotly.newPlot(divId, [{{type:"bar", orientation:"h", x:entries.map(e=>e[1]), y:entries.map(e=>e[0]), marker:{{color}} }}], {{
    title,
    paper_bgcolor:"#fff",
    plot_bgcolor:"#fff",
    margin:{{l:165,r:20,t:45,b:40}},
    font:{{family:"Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif"}}
  }}, {{responsive:true, displaylogo:false}});
}}
function render() {{
  const tabs=document.getElementById("tabs");
  const panels=document.getElementById("panels");
  tabs.innerHTML = PANELS.map((p,i)=>`<button class="tab ${{i===0?"active":""}}" onclick="showTab(${{i}})">${{p[1]}}</button>`).join("");
  panels.innerHTML = PANELS.map((p,i)=>`<section class="panel ${{i===0?"active":""}}" id="panel-${{p[0]}}"></section>`).join("");

  document.getElementById("panel-overview").innerHTML =
    makeCards([
      ["Entities", fmt(DATA.stats.entities)],
      ["Relationships", fmt(DATA.stats.relationships)],
      ["Communities", fmt(DATA.stats.communities)],
      ["Reports", fmt(DATA.stats.communityReports)],
      ["Pure IPC/CPC", fmt(DATA.stats.pureIpcCpc)]
    ]) +
    `<div class="note">${{DATA.notes.filtering}} ${{DATA.notes.layout}}</div>` +
    `<div class="grid2"><div class="chart short" id="typeChart"></div><div class="chart short" id="relTypeChart"></div></div>`;
  barChart("typeChart", DATA.typeDistribution, "Entity type distribution", "#003478");
  barChart("relTypeChart", DATA.relationshipTypeDistribution, "Relationship type pairs", "#00A5E5");

  for (const key of ["core","orgTech","ipc","technology","applicant","community"]) {{
    const net = DATA.networks[key];
    const types = [...new Set(net.nodes.map(n => n.type))];
    document.getElementById(`panel-${{key}}`).innerHTML =
      makeCards([["Nodes", fmt(net.nodes.length)], ["Links", fmt(net.links.length)], ["Network", net.name]]) +
      legend(types) +
      `<div class="chart" id="chart-${{key}}"></div>`;
    drawNetwork(`chart-${{key}}`, net);
  }}

  const rows = DATA.bridgeEntities.map((b,i)=>`<tr><td>${{i+1}}</td><td style="font-weight:800;color:${{COLORS[b.type] || COLORS.OTHER}}">${{b.id}}</td><td>${{b.type}}</td><td>${{fmt(b.bridgeScore)}}</td><td>${{fmt(b.degree)}}</td><td>${{fmt(b.frequency)}}</td></tr>`).join("");
  const relRows = DATA.topRelationships.slice(0,18).map((r,i)=>`<tr><td>${{i+1}}</td><td>${{r.source}}</td><td>${{r.target}}</td><td>${{fmt(r.weight)}}</td><td>${{fmt(r.combined_degree)}}</td><td>${{String(r.description || "").slice(0,150)}}</td></tr>`).join("");
  document.getElementById("panel-bridge").innerHTML =
    makeCards([["Bridge entities", fmt(DATA.bridgeEntities.length)], ["Top relationships", fmt(DATA.topRelationships.length)]]) +
    `<div class="note">Bridge Score는 이웃 entity가 걸쳐 있는 서로 다른 L2 community 수에서 자기 community를 제외해 계산했다.</div>` +
    `<div class="grid2"><div><h3>Bridge Entities</h3><div class="table-wrap"><table><thead><tr><th>#</th><th>Entity</th><th>Type</th><th>Bridge Score</th><th>Degree</th><th>Frequency</th></tr></thead><tbody>${{rows}}</tbody></table></div></div><div><h3>Top Weighted Relationships</h3><div class="table-wrap"><table><thead><tr><th>#</th><th>Source</th><th>Target</th><th>Weight</th><th>Combined degree</th><th>Description</th></tr></thead><tbody>${{relRows}}</tbody></table></div></div></div>`;
}}
render();
</script>
</body>
</html>
"""
    DATA_PATH.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    HTML_PATH.write_text(html_text, encoding="utf-8")


def main() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    data = build_data()
    write_dashboard(data)
    print(f"wrote {DATA_PATH}")
    print(f"wrote {HTML_PATH}")


if __name__ == "__main__":
    main()
