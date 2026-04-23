#!/usr/bin/env python3
"""Export GraphRAG communities as standalone HTML and GraphML files."""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create per-community graph visualizations from GraphRAG output."
    )
    parser.add_argument(
        "--output-root",
        default="workspace/output",
        help="GraphRAG output folder containing parquet files.",
    )
    parser.add_argument(
        "--out-dir",
        default="workspace/community_graphs",
        help="Directory to write HTML, JSON, and GraphML files.",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=1,
        help="Community hierarchy level to export when --community is not given.",
    )
    parser.add_argument(
        "--community",
        type=int,
        action="append",
        help="Specific community id to export. May be repeated.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=12,
        help="Number of largest communities to export for the selected level.",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=80,
        help="Maximum nodes rendered per community HTML.",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.0,
        help="Drop relationships below this weight.",
    )
    return parser.parse_args()


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, list):
        return value
    return [value]


def slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")


def truncate(value: Any, max_chars: int = 280) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= max_chars else text[: max_chars - 1] + "..."


def load_tables(output_root: Path) -> dict[str, pd.DataFrame]:
    return {
        "entities": pd.read_parquet(output_root / "entities.parquet"),
        "relationships": pd.read_parquet(output_root / "relationships.parquet"),
        "communities": pd.read_parquet(output_root / "communities.parquet"),
        "reports": pd.read_parquet(output_root / "community_reports.parquet"),
    }


def choose_communities(
    communities: pd.DataFrame,
    community_ids: list[int] | None,
    level: int,
    top: int,
) -> pd.DataFrame:
    if community_ids:
        selected = communities[communities["community"].isin(community_ids)].copy()
    else:
        selected = communities[communities["level"] == level].copy()
        selected = selected.sort_values("size", ascending=False).head(top)

    if selected.empty:
        raise SystemExit("No matching communities found.")

    return selected.sort_values(["level", "size", "community"], ascending=[True, False, True])


def build_graph_data(
    community_row: pd.Series,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    reports: pd.DataFrame,
    max_nodes: int,
    min_weight: float,
) -> dict[str, Any]:
    entity_ids = set(as_list(community_row["entity_ids"]))
    community_entities = entities[entities["id"].isin(entity_ids)].copy()
    title_set = set(community_entities["title"])

    community_edges = relationships[
        relationships["source"].isin(title_set) & relationships["target"].isin(title_set)
    ].copy()
    if min_weight > 0:
        community_edges = community_edges[community_edges["weight"] >= min_weight]

    node_scores: dict[str, float] = {title: 0.0 for title in title_set}
    for edge in community_edges.itertuples(index=False):
        weight = float(getattr(edge, "weight", 1.0) or 1.0)
        node_scores[edge.source] = node_scores.get(edge.source, 0.0) + weight
        node_scores[edge.target] = node_scores.get(edge.target, 0.0) + weight

    if len(community_entities) > max_nodes:
        degree_fallback = {
            row.title: float(row.degree or 0) + float(row.frequency or 0)
            for row in community_entities.itertuples(index=False)
        }
        keep_titles = {
            title
            for title, _ in sorted(
                node_scores.items(),
                key=lambda item: (item[1], degree_fallback.get(item[0], 0.0)),
                reverse=True,
            )[:max_nodes]
        }
        if len(keep_titles) < max_nodes:
            for title, _ in sorted(
                degree_fallback.items(), key=lambda item: item[1], reverse=True
            ):
                keep_titles.add(title)
                if len(keep_titles) >= max_nodes:
                    break
        community_entities = community_entities[community_entities["title"].isin(keep_titles)]
        community_edges = community_edges[
            community_edges["source"].isin(keep_titles)
            & community_edges["target"].isin(keep_titles)
        ]

    nodes = []
    for row in community_entities.sort_values("degree", ascending=False).itertuples(index=False):
        nodes.append(
            {
                "id": row.title,
                "label": row.title,
                "type": row.type,
                "degree": int(row.degree or 0),
                "frequency": int(row.frequency or 0),
                "description": truncate(row.description, 500),
            }
        )

    edges = []
    for row in community_edges.sort_values("weight", ascending=False).itertuples(index=False):
        edges.append(
            {
                "source": row.source,
                "target": row.target,
                "weight": float(row.weight or 1.0),
                "description": truncate(row.description, 500),
            }
        )

    report_match = reports[reports["community"] == community_row["community"]]
    report = report_match.iloc[0].to_dict() if not report_match.empty else {}

    return {
        "community": int(community_row["community"]),
        "level": int(community_row["level"]),
        "parent": int(community_row["parent"]),
        "size": int(community_row["size"]),
        "title": str(report.get("title") or community_row["title"]),
        "summary": str(report.get("summary") or ""),
        "rank": float(report.get("rank") or 0),
        "nodes": nodes,
        "edges": edges,
    }


def write_graphml(graph_data: dict[str, Any], path: Path) -> None:
    graph = nx.Graph()
    for node in graph_data["nodes"]:
        graph.add_node(
            node["id"],
            label=node["label"],
            type=node["type"],
            degree=node["degree"],
            frequency=node["frequency"],
            description=node["description"],
        )
    for edge in graph_data["edges"]:
        graph.add_edge(
            edge["source"],
            edge["target"],
            weight=edge["weight"],
            description=edge["description"],
        )
    nx.write_graphml(graph, path)


def write_json(graph_data: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(graph_data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_html(graph_data: dict[str, Any], path: Path) -> None:
    data_json = json.dumps(graph_data, ensure_ascii=False).replace("</", "<\\/")
    title = html.escape(f"Community {graph_data['community']} - {graph_data['title']}")
    summary = html.escape(graph_data["summary"])
    node_count = len(graph_data["nodes"])
    edge_count = len(graph_data["edges"])

    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{
      --bg: #111827;
      --panel: #172033;
      --text: #f8fafc;
      --muted: #aeb8c9;
      --edge: rgba(148, 163, 184, 0.42);
    }}
    body {{
      margin: 0;
      background: radial-gradient(circle at 20% 10%, #243b55 0, #111827 38%, #090c14 100%);
      color: var(--text);
      font-family: Georgia, "Times New Roman", serif;
    }}
    header {{
      padding: 28px 34px 14px;
      max-width: 1200px;
      margin: 0 auto;
    }}
    h1 {{ margin: 0 0 10px; font-size: clamp(26px, 4vw, 44px); }}
    .meta {{ color: var(--muted); font-size: 14px; }}
    .summary {{
      margin-top: 14px;
      line-height: 1.55;
      color: #e5e7eb;
      max-width: 980px;
    }}
    main {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 18px 20px 32px;
    }}
    #graph {{
      width: 100%;
      height: 760px;
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 18px;
      background: rgba(8, 13, 24, 0.72);
      box-shadow: 0 18px 70px rgba(0,0,0,0.35);
    }}
    .edge {{ stroke: var(--edge); }}
    .node {{ stroke: rgba(255,255,255,0.72); stroke-width: 1; cursor: grab; }}
    .label {{
      fill: #f8fafc;
      font-size: 11px;
      paint-order: stroke;
      stroke: rgba(8,13,24,0.82);
      stroke-width: 4px;
      pointer-events: none;
    }}
    #tip {{
      position: fixed;
      display: none;
      max-width: 380px;
      padding: 12px 14px;
      border-radius: 12px;
      background: rgba(15,23,42,0.96);
      color: var(--text);
      border: 1px solid rgba(255,255,255,0.14);
      box-shadow: 0 16px 44px rgba(0,0,0,0.35);
      font-size: 13px;
      line-height: 1.45;
      z-index: 3;
    }}
    #tip b {{ display: block; margin-bottom: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <div class="meta">Level {graph_data['level']} · Community {graph_data['community']} · Original size {graph_data['size']} · Rendered nodes {node_count} · Rendered edges {edge_count} · Rank {graph_data['rank']:.2f}</div>
    <p class="summary">{summary}</p>
  </header>
  <main>
    <svg id="graph" role="img" aria-label="Community graph"></svg>
  </main>
  <div id="tip"></div>
  <script id="graph-data" type="application/json">{data_json}</script>
  <script>
    const data = JSON.parse(document.getElementById("graph-data").textContent);
    const svg = document.getElementById("graph");
    const tip = document.getElementById("tip");
    const width = svg.clientWidth || 1100;
    const height = svg.clientHeight || 760;
    svg.setAttribute("viewBox", `0 0 ${{width}} ${{height}}`);

    const palette = {{
      PERSON: "#f59e0b",
      ORGANIZATION: "#38bdf8",
      GEO: "#34d399",
      EVENT: "#f472b6",
      LOCATION: "#34d399",
    }};
    const colorFor = type => palette[type] || "#c4b5fd";
    const radiusFor = node => Math.max(5, Math.min(22, 5 + Math.sqrt(node.degree + node.frequency)));

    const nodes = data.nodes.map((node, index) => ({{
      ...node,
      x: width / 2 + Math.cos(index) * 180,
      y: height / 2 + Math.sin(index) * 180,
      vx: 0,
      vy: 0,
      r: radiusFor(node),
    }}));
    const nodeById = new Map(nodes.map(node => [node.id, node]));
    const edges = data.edges
      .map(edge => ({{...edge, sourceNode: nodeById.get(edge.source), targetNode: nodeById.get(edge.target)}}))
      .filter(edge => edge.sourceNode && edge.targetNode);

    const edgeLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const nodeLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const labelLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
    svg.append(edgeLayer, nodeLayer, labelLayer);

    const edgeEls = edges.map(edge => {{
      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.classList.add("edge");
      line.setAttribute("stroke-width", String(Math.max(0.8, Math.min(5, Math.sqrt(edge.weight)))));
      edgeLayer.appendChild(line);
      return line;
    }});

    const nodeEls = nodes.map(node => {{
      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      circle.classList.add("node");
      circle.setAttribute("r", node.r);
      circle.setAttribute("fill", colorFor(node.type));
      circle.addEventListener("mousemove", event => showTip(event, node));
      circle.addEventListener("mouseleave", hideTip);
      nodeLayer.appendChild(circle);
      return circle;
    }});

    const labelEls = nodes.map(node => {{
      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.classList.add("label");
      text.textContent = node.label.length > 28 ? node.label.slice(0, 27) + "..." : node.label;
      labelLayer.appendChild(text);
      return text;
    }});

    function showTip(event, node) {{
      tip.style.display = "block";
      tip.style.left = `${{event.clientX + 14}}px`;
      tip.style.top = `${{event.clientY + 14}}px`;
      tip.innerHTML = `<b>${{escapeHtml(node.label)}}</b>${{escapeHtml(node.type)}} · degree ${{node.degree}} · frequency ${{node.frequency}}<br>${{escapeHtml(node.description)}}`;
    }}
    function hideTip() {{ tip.style.display = "none"; }}
    function escapeHtml(value) {{
      return String(value || "").replace(/[&<>"']/g, char => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;"}}[char]));
    }}

    function tick() {{
      for (const edge of edges) {{
        const dx = edge.targetNode.x - edge.sourceNode.x;
        const dy = edge.targetNode.y - edge.sourceNode.y;
        const distance = Math.sqrt(dx * dx + dy * dy) || 1;
        const force = (distance - 115) * 0.004;
        const fx = dx / distance * force;
        const fy = dy / distance * force;
        edge.sourceNode.vx += fx;
        edge.sourceNode.vy += fy;
        edge.targetNode.vx -= fx;
        edge.targetNode.vy -= fy;
      }}
      for (let i = 0; i < nodes.length; i++) {{
        for (let j = i + 1; j < nodes.length; j++) {{
          const a = nodes[i];
          const b = nodes[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const distanceSq = Math.max(50, dx * dx + dy * dy);
          const distance = Math.sqrt(distanceSq);
          const force = 120 / distanceSq;
          const fx = dx / distance * force;
          const fy = dy / distance * force;
          a.vx -= fx; a.vy -= fy;
          b.vx += fx; b.vy += fy;
        }}
      }}
      for (const node of nodes) {{
        node.vx += (width / 2 - node.x) * 0.0008;
        node.vy += (height / 2 - node.y) * 0.0008;
        node.vx *= 0.86;
        node.vy *= 0.86;
        node.x = Math.max(node.r + 4, Math.min(width - node.r - 4, node.x + node.vx));
        node.y = Math.max(node.r + 4, Math.min(height - node.r - 4, node.y + node.vy));
      }}
    }}

    function render() {{
      edges.forEach((edge, index) => {{
        const line = edgeEls[index];
        line.setAttribute("x1", edge.sourceNode.x);
        line.setAttribute("y1", edge.sourceNode.y);
        line.setAttribute("x2", edge.targetNode.x);
        line.setAttribute("y2", edge.targetNode.y);
      }});
      nodes.forEach((node, index) => {{
        nodeEls[index].setAttribute("cx", node.x);
        nodeEls[index].setAttribute("cy", node.y);
        labelEls[index].setAttribute("x", node.x + node.r + 3);
        labelEls[index].setAttribute("y", node.y + 4);
      }});
    }}

    let frames = 0;
    function animate() {{
      for (let i = 0; i < 4; i++) tick();
      render();
      frames += 1;
      if (frames < 420) requestAnimationFrame(animate);
    }}
    animate();
  </script>
</body>
</html>
""",
        encoding="utf-8",
    )


def write_index(items: list[dict[str, Any]], out_dir: Path) -> None:
    rows = []
    for item in items:
        rows.append(
            "<tr>"
            f"<td>{item['community']}</td>"
            f"<td>{item['level']}</td>"
            f"<td>{item['size']}</td>"
            f"<td>{item['nodes']}</td>"
            f"<td>{item['edges']}</td>"
            f"<td><a href=\"{html.escape(item['html'])}\">{html.escape(item['title'])}</a></td>"
            f"<td>{html.escape(item['summary'])}</td>"
            "</tr>"
        )
    out_dir.joinpath("index.html").write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GraphRAG Community Graphs</title>
  <style>
    body {{ margin: 32px; font-family: Georgia, "Times New Roman", serif; background: #101827; color: #f8fafc; }}
    a {{ color: #67e8f9; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 24px; }}
    th, td {{ border-bottom: 1px solid rgba(255,255,255,0.12); padding: 10px 8px; vertical-align: top; }}
    th {{ text-align: left; color: #cbd5e1; }}
    td:last-child {{ color: #cbd5e1; }}
  </style>
</head>
<body>
  <h1>GraphRAG Community Graphs</h1>
  <p>Open a community link to view an interactive graph. GraphML files in this folder can be opened with Gephi.</p>
  <table>
    <thead><tr><th>Community</th><th>Level</th><th>Size</th><th>Nodes</th><th>Edges</th><th>Graph</th><th>Summary</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</body>
</html>
""",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = load_tables(output_root)
    selected = choose_communities(
        communities=tables["communities"],
        community_ids=args.community,
        level=args.level,
        top=args.top,
    )

    index_items: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        graph_data = build_graph_data(
            community_row=row,
            entities=tables["entities"],
            relationships=tables["relationships"],
            reports=tables["reports"],
            max_nodes=args.max_nodes,
            min_weight=args.min_weight,
        )
        basename = slugify(f"community_{graph_data['community']}_level_{graph_data['level']}")
        html_path = out_dir / f"{basename}.html"
        graphml_path = out_dir / f"{basename}.graphml"
        json_path = out_dir / f"{basename}.json"

        write_html(graph_data, html_path)
        write_graphml(graph_data, graphml_path)
        write_json(graph_data, json_path)

        index_items.append(
            {
                "community": graph_data["community"],
                "level": graph_data["level"],
                "size": graph_data["size"],
                "nodes": len(graph_data["nodes"]),
                "edges": len(graph_data["edges"]),
                "title": graph_data["title"],
                "summary": truncate(graph_data["summary"], 220),
                "html": html_path.name,
            }
        )

    write_index(index_items, out_dir)
    print(f"Wrote {len(index_items)} community graphs to {out_dir}")
    print(f"Open {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
