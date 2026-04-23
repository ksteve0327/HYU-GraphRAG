#!/usr/bin/env python3
"""Render exported GraphRAG community JSON graphs as SVG and PNG images."""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx


WIDTH = 1800
HEIGHT = 1300
PLOT_TOP = 180
PLOT_BOTTOM = 90
PLOT_LEFT = 90
PLOT_RIGHT = 90

TYPE_COLORS = {
    "PERSON": "#f59e0b",
    "ORGANIZATION": "#38bdf8",
    "GEO": "#34d399",
    "LOCATION": "#34d399",
    "EVENT": "#f472b6",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create static community graph images from exported JSON graphs."
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="Input directory containing community_*.json files. May be repeated.",
    )
    parser.add_argument(
        "--out-dir",
        default="workspace/community_graph_images",
        help="Directory to write level folders, SVGs, PNGs, and gallery index.",
    )
    parser.add_argument(
        "--no-png",
        action="store_true",
        help="Only write SVG files; skip ImageMagick PNG conversion.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit for quick test renders.",
    )
    return parser.parse_args()


def short_text(value: Any, max_chars: int) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 1] + "..."


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def radius(node: dict[str, Any]) -> float:
    score = float(node.get("degree") or 0) + float(node.get("frequency") or 0)
    return max(10.0, min(38.0, 9.0 + math.sqrt(score) * 2.2))


def color(node: dict[str, Any]) -> str:
    return TYPE_COLORS.get(str(node.get("type") or "").upper(), "#c4b5fd")


def build_layout(data: dict[str, Any]) -> dict[str, tuple[float, float]]:
    graph = nx.Graph()
    for node in data["nodes"]:
        graph.add_node(node["id"])
    for edge in data["edges"]:
        if edge["source"] in graph and edge["target"] in graph:
            graph.add_edge(edge["source"], edge["target"], weight=float(edge.get("weight") or 1.0))

    if graph.number_of_nodes() == 0:
        return {}
    if graph.number_of_edges() == 0:
        raw = nx.circular_layout(graph)
    else:
        raw = nx.spring_layout(graph, seed=42, weight="weight", iterations=220, k=None)

    xs = [point[0] for point in raw.values()]
    ys = [point[1] for point in raw.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)

    plot_w = WIDTH - PLOT_LEFT - PLOT_RIGHT
    plot_h = HEIGHT - PLOT_TOP - PLOT_BOTTOM
    return {
        node: (
            PLOT_LEFT + ((point[0] - min_x) / span_x) * plot_w,
            PLOT_TOP + ((point[1] - min_y) / span_y) * plot_h,
        )
        for node, point in raw.items()
    }


def render_svg(data: dict[str, Any]) -> str:
    positions = build_layout(data)
    node_by_id = {node["id"]: node for node in data["nodes"]}

    title = short_text(data.get("title"), 90)
    summary = short_text(data.get("summary"), 260)
    subtitle = (
        f"Level {data.get('level')} · Community {data.get('community')} · "
        f"Original size {data.get('size')} · Nodes {len(data['nodes'])} · Edges {len(data['edges'])}"
    )

    edge_lines: list[str] = []
    for edge in data["edges"]:
        source = edge.get("source")
        target = edge.get("target")
        if source not in positions or target not in positions:
            continue
        x1, y1 = positions[source]
        x2, y2 = positions[target]
        weight = max(0.8, min(6.0, math.sqrt(float(edge.get("weight") or 1.0))))
        edge_lines.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="rgba(148,163,184,0.42)" stroke-width="{weight:.2f}" />'
        )

    node_circles: list[str] = []
    labels: list[str] = []
    for node_id, (x, y) in positions.items():
        node = node_by_id[node_id]
        r = radius(node)
        label = short_text(node.get("label") or node_id, 24)
        tooltip = short_text(node.get("description"), 500)
        node_circles.append(
            f'<g><title>{esc(node.get("label"))} | {esc(node.get("type"))} | '
            f'degree {esc(node.get("degree"))} | {esc(tooltip)}</title>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color(node)}" '
            f'stroke="rgba(255,255,255,0.8)" stroke-width="1.5" /></g>'
        )
        if r >= 13 or float(node.get("degree") or 0) >= 5:
            labels.append(
                f'<text x="{x + r + 5:.2f}" y="{y + 4:.2f}" class="label">{esc(label)}</text>'
            )

    legend_items = []
    for index, (node_type, node_color) in enumerate(TYPE_COLORS.items()):
        x = WIDTH - 390 + (index % 2) * 180
        y = 72 + (index // 2) * 30
        legend_items.append(
            f'<circle cx="{x}" cy="{y}" r="7" fill="{node_color}" />'
            f'<text x="{x + 14}" y="{y + 5}" class="legend">{esc(node_type)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
  <defs>
    <radialGradient id="bg" cx="20%" cy="10%" r="95%">
      <stop offset="0%" stop-color="#243b55"/>
      <stop offset="45%" stop-color="#111827"/>
      <stop offset="100%" stop-color="#080b13"/>
    </radialGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="14" stdDeviation="20" flood-color="#000000" flood-opacity="0.35"/>
    </filter>
    <style>
      .title {{ fill: #f8fafc; font: 700 44px Georgia, serif; }}
      .subtitle {{ fill: #cbd5e1; font: 22px Georgia, serif; }}
      .summary {{ fill: #dbe4f0; font: 20px Georgia, serif; }}
      .label {{
        fill: #f8fafc;
        font: 18px Georgia, serif;
        paint-order: stroke;
        stroke: rgba(8,13,24,0.9);
        stroke-width: 6px;
        stroke-linejoin: round;
      }}
      .legend {{ fill: #dbe4f0; font: 18px Georgia, serif; }}
    </style>
  </defs>
  <rect width="100%" height="100%" fill="url(#bg)"/>
  <rect x="48" y="40" width="{WIDTH - 96}" height="{HEIGHT - 80}" rx="30" fill="rgba(15,23,42,0.42)" stroke="rgba(255,255,255,0.11)" filter="url(#shadow)"/>
  <text x="82" y="92" class="title">{esc(title)}</text>
  <text x="82" y="128" class="subtitle">{esc(subtitle)}</text>
  <text x="82" y="160" class="summary">{esc(summary)}</text>
  <g>{''.join(legend_items)}</g>
  <g>{''.join(edge_lines)}</g>
  <g>{''.join(node_circles)}</g>
  <g>{''.join(labels)}</g>
</svg>
"""


def convert_to_png(svg_path: Path, png_path: Path) -> bool:
    quicklook = shutil.which("qlmanage")
    if quicklook is not None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            command = [quicklook, "-t", "-s", "1800", "-o", str(tmp_path), str(svg_path)]
            try:
                subprocess.run(
                    command,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except subprocess.CalledProcessError as exc:
                print(
                    f"QuickLook PNG conversion failed for {svg_path.name}: "
                    f"{exc.stderr.decode(errors='ignore')[:400]}"
                )
            else:
                generated = tmp_path / f"{svg_path.name}.png"
                if generated.exists():
                    shutil.move(str(generated), png_path)
                    return True

    converter = shutil.which("convert") or shutil.which("magick")
    if converter is None:
        return False

    command = [converter, "-density", "160", str(svg_path), str(png_path)]
    if Path(converter).name == "magick":
        command = [converter, "convert", "-density", "160", str(svg_path), str(png_path)]

    try:
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        print(f"PNG conversion failed for {svg_path.name}: {exc.stderr.decode(errors='ignore')[:400]}")
        return False
    return True


def render_file(json_path: Path, out_dir: Path, write_png: bool) -> tuple[Path, Path | None, dict[str, Any]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    level_dir = out_dir / f"level_{data['level']}"
    level_dir.mkdir(parents=True, exist_ok=True)

    stem = json_path.stem
    svg_path = level_dir / f"{stem}.svg"
    png_path = level_dir / f"{stem}.png"
    svg_path.write_text(render_svg(data), encoding="utf-8")

    rendered_png = png_path if write_png and convert_to_png(svg_path, png_path) else None
    return svg_path, rendered_png, data


def write_gallery(items: list[dict[str, Any]], out_dir: Path) -> None:
    cards = []
    for item in items:
        thumb = item.get("png") or item["svg"]
        cards.append(
            f"""<a class="card" href="{esc(item['svg'])}">
  <img src="{esc(thumb)}" alt="{esc(item['title'])}">
  <div class="meta">Level {item['level']} · Community {item['community']} · Nodes {item['nodes']} · Edges {item['edges']}</div>
  <h2>{esc(item['title'])}</h2>
</a>"""
        )

    out_dir.joinpath("index.html").write_text(
        f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GraphRAG Community Graph Images</title>
  <style>
    body {{ margin: 32px; background: #0b1020; color: #f8fafc; font-family: Georgia, "Times New Roman", serif; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 18px; }}
    .card {{ display: block; color: inherit; text-decoration: none; background: #111827; border: 1px solid rgba(255,255,255,0.12); border-radius: 16px; overflow: hidden; }}
    .card:hover {{ border-color: #67e8f9; }}
    img {{ width: 100%; aspect-ratio: 18 / 13; object-fit: cover; display: block; background: #111827; }}
    .meta {{ color: #93a4b8; font-size: 13px; padding: 12px 14px 0; }}
    h2 {{ font-size: 17px; line-height: 1.25; padding: 4px 14px 16px; margin: 0; }}
  </style>
</head>
<body>
  <h1>GraphRAG Community Graph Images</h1>
  <p>{len(items)} community graph images exported as SVG{", with PNG copies" if any(item.get("png") for item in items) else ""}.</p>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
""",
        encoding="utf-8",
    )


def discover_inputs(paths: list[str]) -> list[Path]:
    if not paths:
        paths = [
            "workspace/community_graphs_level_1",
            "workspace/community_graphs_level_2",
            "workspace/community_graphs_level_3",
            "workspace/community_graphs_level_4",
        ]
    json_files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file() and path.suffix == ".json":
            json_files.append(path)
        elif path.is_dir():
            json_files.extend(sorted(path.glob("community_*.json")))
    return sorted(json_files)


def main() -> None:
    args = parse_args()
    json_files = discover_inputs(args.input)
    if args.limit > 0:
        json_files = json_files[: args.limit]
    if not json_files:
        raise SystemExit("No community JSON files found.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_png = not args.no_png

    gallery_items: list[dict[str, Any]] = []
    for index, json_path in enumerate(json_files, 1):
        svg_path, png_path, data = render_file(json_path, out_dir, write_png=write_png)
        gallery_items.append(
            {
                "level": data["level"],
                "community": data["community"],
                "title": data["title"],
                "nodes": len(data["nodes"]),
                "edges": len(data["edges"]),
                "svg": svg_path.relative_to(out_dir).as_posix(),
                "png": png_path.relative_to(out_dir).as_posix() if png_path else "",
            }
        )
        if index % 50 == 0 or index == len(json_files):
            print(f"Rendered {index}/{len(json_files)}")

    write_gallery(gallery_items, out_dir)
    print(f"Wrote image gallery to {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
