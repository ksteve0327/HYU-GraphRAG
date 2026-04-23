#!/usr/bin/env python3
"""Render one high-resolution community network map per hierarchy level."""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


WIDTH = 7600
HEIGHT = 7600
PADDING_LEFT = 560
PADDING_RIGHT = 1880
PADDING_TOP = 980
PADDING_BOTTOM = 700

PALETTE = [
    "#2563eb",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#be123c",
    "#65a30d",
    "#c2410c",
    "#4f46e5",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export one high-resolution community-level network map per level."
    )
    parser.add_argument(
        "--output-root",
        default="workspace/output",
        help="GraphRAG output folder containing parquet files.",
    )
    parser.add_argument(
        "--out-dir",
        default="workspace/level_network_maps",
        help="Directory to write SVG, PNG, JSON, and gallery files.",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4],
        help="Community levels to render.",
    )
    parser.add_argument(
        "--max-edges",
        type=int,
        default=2400,
        help="Keep the strongest N inter-community edges per level. Use 0 for all.",
    )
    parser.add_argument(
        "--label-top",
        type=int,
        default=70,
        help="Label the largest N communities in each map.",
    )
    parser.add_argument(
        "--png-size",
        type=int,
        default=5600,
        help="QuickLook PNG thumbnail size. SVG remains fully vector.",
    )
    parser.add_argument(
        "--no-png",
        action="store_true",
        help="Only write SVG files; skip PNG conversion.",
    )
    return parser.parse_args()


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def short_text(value: Any, max_chars: int) -> str:
    text = " ".join(("" if value is None else str(value)).split())
    return text if len(text) <= max_chars else text[: max_chars - 1] + "..."


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, list):
        return value
    return [value]


def convert_svg_to_png(svg_path: Path, png_path: Path, size: int) -> bool:
    quicklook = shutil.which("qlmanage")
    if quicklook is None:
        return False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        command = [quicklook, "-t", "-s", str(size), "-o", str(tmp_path), str(svg_path)]
        try:
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as exc:
            print(
                f"PNG conversion failed for {svg_path.name}: "
                f"{exc.stderr.decode(errors='ignore')[:400]}"
            )
            return False

        generated = tmp_path / f"{svg_path.name}.png"
        if not generated.exists():
            return False
        shutil.move(str(generated), png_path)
        return True


def load_tables(output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    entities = pd.read_parquet(output_root / "entities.parquet")
    relationships = pd.read_parquet(output_root / "relationships.parquet")
    communities = pd.read_parquet(output_root / "communities.parquet")
    reports = pd.read_parquet(output_root / "community_reports.parquet")
    return entities, relationships, communities, reports


def build_level_graph(
    level: int,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    communities: pd.DataFrame,
    reports: pd.DataFrame,
    max_edges: int,
) -> dict[str, Any]:
    level_communities = communities[communities["level"] == level].copy()
    if level_communities.empty:
        raise ValueError(f"No communities found for level {level}")

    report_by_community = {
        int(row.community): row
        for row in reports[reports["level"] == level].itertuples(index=False)
    }
    entity_id_to_title = dict(zip(entities["id"], entities["title"], strict=False))
    title_to_community: dict[str, int] = {}

    nodes: dict[int, dict[str, Any]] = {}
    for row in level_communities.itertuples(index=False):
        community_id = int(row.community)
        report = report_by_community.get(community_id)
        report_title = getattr(report, "title", None) if report is not None else None
        report_summary = getattr(report, "summary", "") if report is not None else ""
        report_rank = float(getattr(report, "rank", 0) or 0) if report is not None else 0.0

        entity_ids = as_list(row.entity_ids)
        for entity_id in entity_ids:
            title = entity_id_to_title.get(entity_id)
            if title:
                title_to_community[title] = community_id

        nodes[community_id] = {
            "id": community_id,
            "label": f"C{community_id}",
            "title": str(report_title or row.title),
            "summary": str(report_summary or ""),
            "size": int(row.size),
            "rank": report_rank,
            "parent": int(row.parent),
            "internal_weight": 0.0,
            "internal_edges": 0,
        }

    edge_weights: dict[tuple[int, int], float] = defaultdict(float)
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)

    for rel in relationships.itertuples(index=False):
        source_community = title_to_community.get(rel.source)
        target_community = title_to_community.get(rel.target)
        if source_community is None or target_community is None:
            continue

        weight = float(rel.weight or 1.0)
        if source_community == target_community:
            nodes[source_community]["internal_weight"] += weight
            nodes[source_community]["internal_edges"] += 1
            continue

        source, target = sorted((source_community, target_community))
        edge_weights[(source, target)] += weight
        edge_counts[(source, target)] += 1

    edges = [
        {
            "source": source,
            "target": target,
            "weight": weight,
            "count": edge_counts[(source, target)],
        }
        for (source, target), weight in edge_weights.items()
    ]
    edges.sort(key=lambda edge: (edge["weight"], edge["count"]), reverse=True)
    if max_edges > 0:
        edges = edges[:max_edges]

    graph = nx.Graph()
    for node in nodes.values():
        graph.add_node(node["id"], **node)
    for edge in edges:
        graph.add_edge(
            edge["source"],
            edge["target"],
            weight=edge["weight"],
            count=edge["count"],
        )

    return {
        "level": level,
        "nodes": list(nodes.values()),
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "total_communities": int(len(level_communities)),
        "max_size": int(level_communities["size"].max()),
        "median_size": float(level_communities["size"].median()),
        "graph": graph,
    }


def compute_layout(graph: nx.Graph) -> dict[int, tuple[float, float]]:
    if graph.number_of_nodes() == 0:
        return {}
    if graph.number_of_edges() == 0:
        raw = nx.circular_layout(graph)
    else:
        k = 2.4 / math.sqrt(max(graph.number_of_nodes(), 1))
        raw = nx.spring_layout(
            graph,
            seed=42,
            weight="weight",
            iterations=900,
            k=k,
            scale=1.0,
        )

    xs = [coord[0] for coord in raw.values()]
    ys = [coord[1] for coord in raw.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)
    plot_w = WIDTH - PADDING_LEFT - PADDING_RIGHT
    plot_h = HEIGHT - PADDING_TOP - PADDING_BOTTOM

    return {
        int(node): (
            PADDING_LEFT + ((coord[0] - min_x) / span_x) * plot_w,
            PADDING_TOP + ((coord[1] - min_y) / span_y) * plot_h,
        )
        for node, coord in raw.items()
    }


def node_radius(node: dict[str, Any], max_size: int) -> float:
    size = max(1, int(node["size"]))
    scale = math.sqrt(size) / math.sqrt(max(max_size, 1))
    return 24 + scale * 118


def node_color(node: dict[str, Any]) -> str:
    parent = int(node.get("parent", -1))
    key = int(node["id"]) if parent < 0 else parent
    return PALETTE[abs(key) % len(PALETTE)]


def render_svg(level_data: dict[str, Any], label_top: int) -> str:
    graph: nx.Graph = level_data["graph"]
    positions = compute_layout(graph)
    node_by_id = {int(node["id"]): node for node in level_data["nodes"]}
    label_ids = {
        int(node["id"])
        for node in sorted(level_data["nodes"], key=lambda item: item["size"], reverse=True)[
            :label_top
        ]
    }

    max_size = max(node["size"] for node in level_data["nodes"])
    max_edge = max((edge["weight"] for edge in level_data["edges"]), default=1.0)

    edge_elements: list[str] = []
    for edge in sorted(level_data["edges"], key=lambda item: item["weight"]):
        source = int(edge["source"])
        target = int(edge["target"])
        if source not in positions or target not in positions:
            continue
        x1, y1 = positions[source]
        x2, y2 = positions[target]
        stroke_width = 1.4 + 13.5 * (math.sqrt(edge["weight"]) / math.sqrt(max_edge))
        opacity = 0.16 + 0.38 * (edge["weight"] / max_edge)
        edge_elements.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="#64748b" stroke-width="{stroke_width:.2f}" stroke-opacity="{opacity:.3f}" />'
        )

    node_elements: list[str] = []
    label_elements: list[str] = []
    for node_id, (x, y) in positions.items():
        node = node_by_id[node_id]
        radius = node_radius(node, max_size=max_size)
        color = node_color(node)
        title = short_text(node["title"], 120)
        summary = short_text(node["summary"], 520)
        node_elements.append(
            f'<g><title>{esc(title)} | community {node_id} | size {node["size"]} | '
            f'internal edges {node["internal_edges"]} | {esc(summary)}</title>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{color}" '
            f'fill-opacity="0.93" stroke="#0f172a" stroke-opacity="0.80" stroke-width="4" /></g>'
        )
        if node_id in label_ids:
            label = short_text(title, 30)
            label_elements.append(
                f'<text x="{x + radius + 18:.2f}" y="{y + 8:.2f}" '
                f'font-family="Avenir Next, Helvetica, Arial, sans-serif" font-size="34" fill="#111827" '
                f'stroke="#ffffff" stroke-width="11" paint-order="stroke" '
                f'stroke-linejoin="round">C{node_id}: {esc(label)}</text>'
            )

    title = f"GraphRAG Community Network Map - Level {level_data['level']}"
    subtitle = (
        f"{level_data['node_count']} communities · {level_data['edge_count']} inter-community links · "
        f"max size {level_data['max_size']} · median size {level_data['median_size']:.1f}"
    )
    explanation = (
        "Each node is one GraphRAG community. Node size reflects the number of entities in the community. "
        "Edge thickness reflects the aggregated relationship weight between communities."
    )

    legend_rows = []
    legend_data = [
        ("Node", "Community"),
        ("Size", "Entity count"),
        ("Edge", "Inter-community relationship strength"),
        ("Label", f"Top {label_top} largest communities"),
    ]
    for idx, (key, value) in enumerate(legend_data):
        y = 195 + idx * 54
        legend_rows.append(
            f'<text x="{WIDTH - 1620}" y="{y}" font-family="Avenir Next, Helvetica, Arial, sans-serif" '
            f'font-size="34" fill="#334155">{esc(key)}: {esc(value)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
  <defs>
    <radialGradient id="bg" cx="20%" cy="10%" r="95%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="45%" stop-color="#f8fafc"/>
      <stop offset="100%" stop-color="#e2e8f0"/>
    </radialGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="18" stdDeviation="28" flood-color="#64748b" flood-opacity="0.24"/>
    </filter>
  </defs>
  <rect width="100%" height="100%" fill="url(#bg)"/>
  <rect x="130" y="120" width="{WIDTH - 260}" height="{HEIGHT - 240}" rx="58" fill="#ffffff" fill-opacity="0.74" stroke="#cbd5e1" stroke-opacity="0.95" filter="url(#shadow)"/>
  <text x="240" y="230" font-family="Avenir Next, Helvetica, Arial, sans-serif" font-size="92" font-weight="800" fill="#0f172a">{esc(title)}</text>
  <text x="245" y="310" font-family="Avenir Next, Helvetica, Arial, sans-serif" font-size="46" fill="#334155">{esc(subtitle)}</text>
  <text x="245" y="382" font-family="Avenir Next, Helvetica, Arial, sans-serif" font-size="38" fill="#475569">{esc(explanation)}</text>
  <g>{''.join(legend_rows)}</g>
  <g>{''.join(edge_elements)}</g>
  <g>{''.join(node_elements)}</g>
  <g>{''.join(label_elements)}</g>
</svg>
"""


def write_gallery(items: list[dict[str, Any]], out_dir: Path) -> None:
    cards = []
    for item in items:
        cards.append(
            f"""<a class="card" href="{esc(item['png'])}">
  <img src="{esc(item['png'])}" alt="Level {item['level']} community map">
  <h2>Level {item['level']}</h2>
  <p>{item['nodes']} communities · {item['edges']} links</p>
</a>"""
        )

    out_dir.joinpath("index.html").write_text(
        f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GraphRAG Level Network Maps</title>
  <style>
    body {{ margin: 34px; background: #f8fafc; color: #0f172a; font-family: Avenir Next, Helvetica, Arial, sans-serif; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 22px; }}
    .card {{ display: block; color: inherit; text-decoration: none; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 20px; overflow: hidden; box-shadow: 0 18px 40px rgba(15,23,42,0.10); }}
    .card:hover {{ border-color: #2563eb; }}
    img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: contain; display: block; background: #ffffff; }}
    h2 {{ margin: 18px 18px 4px; }}
    p {{ margin: 0 18px 20px; color: #475569; }}
  </style>
</head>
<body>
  <h1>GraphRAG Level Network Maps</h1>
  <p>One high-resolution network map per community hierarchy level.</p>
  <div class="grid">{''.join(cards)}</div>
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

    entities, relationships, communities, reports = load_tables(output_root)
    gallery_items: list[dict[str, Any]] = []

    for level in args.levels:
        print(f"Rendering level {level}...")
        level_data = build_level_graph(
            level=level,
            entities=entities,
            relationships=relationships,
            communities=communities,
            reports=reports,
            max_edges=args.max_edges,
        )
        svg_path = out_dir / f"community_level_{level}_network_map.svg"
        png_path = out_dir / f"community_level_{level}_network_map.png"
        json_path = out_dir / f"community_level_{level}_network_map.json"

        svg_path.write_text(render_svg(level_data, label_top=args.label_top), encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {
                    key: value
                    for key, value in level_data.items()
                    if key != "graph"
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if not args.no_png:
            convert_svg_to_png(svg_path, png_path, size=args.png_size)

        gallery_items.append(
            {
                "level": level,
                "nodes": level_data["node_count"],
                "edges": level_data["edge_count"],
                "png": png_path.name if png_path.exists() else svg_path.name,
            }
        )

    write_gallery(gallery_items, out_dir)
    print(f"Wrote level network maps to {out_dir}")
    print(f"Open {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
