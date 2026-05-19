#!/usr/bin/env python3
"""Build the workspace_patent_v3 integrated GraphRAG + paper EXP report."""

from __future__ import annotations

import html
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
OUTPUT_DIR = ROOT / "output"
EXP_DIR = ROOT / "experiments" / "paper_exp12_v3"
INPUT_CSV = ROOT / "input" / "patent_graphrag_input_v3.csv"
VIS_DIR = ROOT / "report_visualizations"
PROMPT_DIR = ROOT / "prompts"
NETWORK_DASHBOARD = VIS_DIR / "graphrag_v3_network_dashboard.html"
NETWORK_DATA = VIS_DIR / "graphrag_v3_network_data.json"
NETWORK_BUILDER = VIS_DIR / "build_v3_network_dashboard.py"

MAIN_MD = REPORT_DIR / "graphrag_main_report.md"
MAIN_HTML = REPORT_DIR / "graphrag_main_report.html"
INTEGRATED_MD = REPORT_DIR / "graphrag_v3_integrated_report.md"
INTEGRATED_HTML = REPORT_DIR / "graphrag_v3_integrated_report.html"

CONDITIONS = ["GR-L0", "GR-L1", "GR-L2", "GR-L3", "GR-L4", "GR-L5", "SS", "TS-full"]
METRICS = ["comprehensiveness", "diversity", "empowerment", "directness"]

HYU_BLUE = "#003478"
HYU_SKY = "#00A5E5"
HYU_RED = "#C8102E"
INK = "#182235"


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def fmt_float(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return ""
    text = f"{number:,.{digits}f}"
    return text if digits == 0 else text.rstrip("0").rstrip(".")


def fmt_usd(value: Any, digits: int = 4) -> str:
    try:
        return f"${float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def short(text: Any, limit: int = 90) -> str:
    value = clean(text, "")
    return value if len(value) <= limit else value[: limit - 1] + "…"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        cells = [str(cell).replace("\n", "<br>").replace("|", "\\|") for cell in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def html_table(headers: list[str], rows: list[list[Any]], class_name: str = "") -> str:
    cls = f' class="{html.escape(class_name)}"' if class_name else ""
    out = [f"<div class=\"table-wrap\"><table{cls}><thead><tr>"]
    out.extend(f"<th>{html.escape(str(h))}</th>" for h in headers)
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        out.extend(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def score_matrix(pairwise: pd.DataFrame, metric: str) -> pd.DataFrame:
    values: dict[str, dict[str, float]] = {c: {} for c in CONDITIONS}
    metric_df = pairwise[pairwise["metric"] == metric].copy()
    for row_cond in CONDITIONS:
        for col_cond in CONDITIONS:
            if row_cond == col_cond:
                values[row_cond][col_cond] = 50.0
                continue
            mask = (
                ((metric_df["condition_a"] == row_cond) & (metric_df["condition_b"] == col_cond))
                | ((metric_df["condition_a"] == col_cond) & (metric_df["condition_b"] == row_cond))
            )
            subset = metric_df[mask]
            scores: list[float] = []
            for item in subset.itertuples(index=False):
                if item.condition_a == row_cond:
                    scores.append(float(item.score_a))
                else:
                    scores.append(float(item.score_b))
            values[row_cond][col_cond] = sum(scores) / len(scores) if scores else float("nan")
    return pd.DataFrame(values).T[CONDITIONS]


def matrix_to_rows(matrix: pd.DataFrame) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, row in matrix.iterrows():
        rows.append([idx] + [fmt_float(row[col], 0) for col in CONDITIONS])
    return rows


def build_exp1_summary(matrices: dict[str, pd.DataFrame]) -> list[list[str]]:
    rows: list[list[str]] = []
    for metric, matrix in matrices.items():
        for condition in CONDITIONS:
            others = [c for c in CONDITIONS if c != condition]
            avg_all = matrix.loc[condition, others].mean()
            rows.append(
                [
                    metric,
                    condition,
                    fmt_float(avg_all, 1),
                    "" if condition == "SS" else fmt_float(matrix.loc[condition, "SS"], 1),
                    "" if condition == "TS-full" else fmt_float(matrix.loc[condition, "TS-full"], 1),
                ]
            )
    return rows


def build_graph_stats() -> dict[str, Any]:
    input_df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    documents = pd.read_parquet(OUTPUT_DIR / "documents.parquet")
    text_units = pd.read_parquet(OUTPUT_DIR / "text_units.parquet")
    entities = pd.read_parquet(OUTPUT_DIR / "entities.parquet")
    relationships = pd.read_parquet(OUTPUT_DIR / "relationships.parquet")
    communities = pd.read_parquet(OUTPUT_DIR / "communities.parquet")
    reports = pd.read_parquet(OUTPUT_DIR / "community_reports.parquet")

    level_rows: list[list[str]] = []
    for level in sorted(communities["level"].unique()):
        comm_count = int((communities["level"] == level).sum())
        report_count = int((reports["level"] == level).sum())
        level_rows.append(
            [
                f"L{int(level)}",
                fmt_int(comm_count),
                fmt_int(report_count),
                fmt_int(comm_count - report_count),
                f"{report_count / comm_count * 100:.2f}%" if comm_count else "0%",
            ]
        )

    missing_reports = (
        communities[["community", "level"]]
        .merge(reports[["community", "level"]], on=["community", "level"], how="left", indicator=True)
        .query("_merge == 'left_only'")
    )
    missing_rows = [
        [f"L{int(row.level)}", int(row.community)]
        for row in missing_reports.itertuples(index=False)
    ]

    entity_type_counts = (
        entities["type"]
        .map(lambda x: clean(x, "OTHER").upper())
        .value_counts()
        .rename_axis("type")
        .reset_index(name="count")
    )
    entity_type_rows = [[row.type, fmt_int(row.count)] for row in entity_type_counts.itertuples(index=False)]

    top_entities = entities.sort_values(["degree", "frequency"], ascending=[False, False]).head(15)
    top_entity_rows = [
        [
            row.title,
            row.type,
            fmt_int(row.frequency),
            fmt_int(row.degree),
            short(row.description, 120),
        ]
        for row in top_entities.itertuples(index=False)
    ]

    top_relationships = relationships.sort_values(["weight", "combined_degree"], ascending=[False, False]).head(15)
    top_relationship_rows = [
        [
            row.source,
            row.target,
            fmt_float(row.weight, 1),
            fmt_int(row.combined_degree),
            short(row.description, 130),
        ]
        for row in top_relationships.itertuples(index=False)
    ]

    top_reports = reports.sort_values(["rank", "size"], ascending=[False, False]).head(12)
    top_report_rows = [
        [
            f"L{int(row.level)}",
            int(row.community),
            fmt_float(row.rank, 1),
            fmt_int(row.size),
            short(row.title, 80),
            short(row.summary, 150),
        ]
        for row in top_reports.itertuples(index=False)
    ]

    dataset_rows = [
        ["특허 문서", fmt_int(len(input_df)), "전처리 후 GraphRAG 입력 CSV의 row 수"],
        ["입력 컬럼", fmt_int(len(input_df.columns)), "특허 식별자, 분류, IPC/CPC, 출원인, 요약/청구항 등"],
        ["GraphRAG documents", fmt_int(len(documents)), "GraphRAG 문서 테이블"],
        ["Text units", fmt_int(len(text_units)), "1,200 token chunk, 100 token overlap"],
        ["Text unit tokens", fmt_int(text_units["n_tokens"].sum()), f"평균 {fmt_float(text_units['n_tokens'].mean(), 1)} tokens/chunk"],
        ["Entities", fmt_int(len(entities)), "LLM 추출 entity"],
        ["Relationships", fmt_int(len(relationships)), "LLM 추출 relationship"],
        ["Communities", fmt_int(len(communities)), "계층 커뮤니티 전체"],
        ["Community reports", fmt_int(len(reports)), "생성 완료된 community report"],
    ]

    preprocess_rows = [
        ["patent_id, 출원번호, 공개번호, 등록번호", "식별/추적", "문헌 단위 추적과 source reference의 기준"],
        ["발명의 명칭, 요약, 대표청구항", "기술 내용", "기술 문제, 장치/방법, 핵심 청구항을 entity/relationship 추출에 제공"],
        ["AI요약(목적), AI요약(솔루션), AI요약(목적+솔루션)", "문제-해결 구조", "특허 도메인의 purpose/solution 관계를 강화"],
        ["중분류, 중분류명, 소분류, 소분류명", "특허 분류", "AA/AAD 같은 코드가 의미 없이 분리되지 않도록 설명명을 함께 입력"],
        ["메인 IPC, 메인 IPC 설명, 전체 IPC, 전체 IPC 설명", "기술 분류", "G06N-003/08 같은 IPC 코드의 의미를 patent_class entity에 반영"],
        ["메인 CPC, 전체 CPC", "보조 분류", "IPC와 함께 기술 영역의 cross-category 연결을 보강"],
        ["출원인정리, 출원인정규화, 현재권리자정리, 현재권리자정규화", "권리자 정규화", "Samsung Electronics/삼성전자 같은 alias 분리를 줄임"],
        ["국가코드, 출원인 국적, 현재권리자 국적", "지역/국적", "출원 전략과 지역 분포 해석에 사용"],
        ["출원일, 출원연도, 공개일, 등록일, 법적상태", "시간/상태", "기술 변화와 권리 상태 분석에 사용"],
        ["graphrag_text", "최종 입력 텍스트", "위 컬럼을 특허ID, 기술 도메인, 분류명, IPC 설명, 출원인 정규화, 목적/솔루션, 요약, 대표청구항 순서로 결합"],
    ]

    network_data = json.loads(NETWORK_DATA.read_text(encoding="utf-8")) if NETWORK_DATA.exists() else {}
    network_rows: list[list[str]] = []
    if network_data:
        labels = {
            "core": "Core entity network",
            "orgTech": "Organization-technology network",
            "ipc": "IPC/CPC technology network",
            "technology": "Technology-only internal network",
            "applicant": "Applicant-only portfolio network",
            "community": "Community hierarchy network",
        }
        for key, label in labels.items():
            net = network_data.get("networks", {}).get(key, {})
            network_rows.append(
                [
                    label,
                    fmt_int(len(net.get("nodes", []))),
                    fmt_int(len(net.get("links", []))),
                    {
                        "core": "GraphRAG 전체 entity-relationship 중 degree/weight가 높은 핵심 허브 구조",
                        "orgTech": "출원인/권리자와 기술·제품·부품·공정 entity의 직접 연결",
                        "ipc": "순수 IPC/CPC 코드와 기술 entity의 연결 구조",
                        "technology": "조직/분류를 제외한 기술·부품·공정·제품 내부 구조",
                        "applicant": "공유 기술 포트폴리오 기반 출원인 간 유사 네트워크",
                        "community": "L0-L2 parent-child community hierarchy",
                    }[key],
                ]
            )
    bridge_rows = [
        [idx + 1, item["id"], item["type"], fmt_int(item["bridgeScore"]), fmt_int(item["degree"])]
        for idx, item in enumerate(network_data.get("bridgeEntities", [])[:12])
    ]

    settings_text = (ROOT / "settings.yaml").read_text(encoding="utf-8")
    prompt_files = sorted(path.name for path in PROMPT_DIR.glob("*.txt"))
    settings_snapshot = {
        "completion_model": clean(re.search(r"default_completion_model:[\s\S]*?model:\s*([^\n]+)", settings_text).group(1))
        if re.search(r"default_completion_model:[\s\S]*?model:\s*([^\n]+)", settings_text)
        else "unknown",
        "embedding_model": clean(re.search(r"default_embedding_model:[\s\S]*?model:\s*([^\n]+)", settings_text).group(1))
        if re.search(r"default_embedding_model:[\s\S]*?model:\s*([^\n]+)", settings_text)
        else "unknown",
        "chunk_size": clean(re.search(r"chunking:[\s\S]*?size:\s*(\d+)", settings_text).group(1))
        if re.search(r"chunking:[\s\S]*?size:\s*(\d+)", settings_text)
        else "unknown",
        "chunk_overlap": clean(re.search(r"chunking:[\s\S]*?overlap:\s*(\d+)", settings_text).group(1))
        if re.search(r"chunking:[\s\S]*?overlap:\s*(\d+)", settings_text)
        else "unknown",
        "max_gleanings": clean(re.search(r"extract_graph:[\s\S]*?max_gleanings:\s*(\d+)", settings_text).group(1))
        if re.search(r"extract_graph:[\s\S]*?max_gleanings:\s*(\d+)", settings_text)
        else "unknown",
        "community_max_length": clean(re.search(r"community_reports:[\s\S]*?max_length:\s*(\d+)", settings_text).group(1))
        if re.search(r"community_reports:[\s\S]*?max_length:\s*(\d+)", settings_text)
        else "unknown",
        "community_max_input_length": clean(re.search(r"community_reports:[\s\S]*?max_input_length:\s*(\d+)", settings_text).group(1))
        if re.search(r"community_reports:[\s\S]*?max_input_length:\s*(\d+)", settings_text)
        else "unknown",
    }

    return {
        "input_df": input_df,
        "documents": documents,
        "text_units": text_units,
        "entities": entities,
        "relationships": relationships,
        "communities": communities,
        "reports": reports,
        "dataset_rows": dataset_rows,
        "preprocess_rows": preprocess_rows,
        "level_rows": level_rows,
        "missing_rows": missing_rows,
        "entity_type_rows": entity_type_rows,
        "top_entity_rows": top_entity_rows,
        "top_relationship_rows": top_relationship_rows,
        "top_report_rows": top_report_rows,
        "entity_type_chart": entity_type_counts.to_dict("records"),
        "community_level_chart": [
            {
                "level": f"L{int(level)}",
                "communities": int((communities["level"] == level).sum()),
                "reports": int((reports["level"] == level).sum()),
            }
            for level in sorted(communities["level"].unique())
        ],
        "network_data": network_data,
        "network_rows": network_rows,
        "bridge_rows": bridge_rows,
        "prompt_files": prompt_files,
        "settings_snapshot": settings_snapshot,
    }


def build_exp_stats() -> dict[str, Any]:
    pairwise = pd.read_csv(EXP_DIR / "pairwise_scores.csv")
    claims = pd.read_csv(EXP_DIR / "claim_metrics.csv")
    questions = json.loads((EXP_DIR / "questions.json").read_text(encoding="utf-8"))
    answers = pd.DataFrame(read_jsonl(EXP_DIR / "answers.jsonl"))
    calls = pd.DataFrame(read_jsonl(EXP_DIR / "call_logs.jsonl"))
    progress = json.loads((EXP_DIR / "progress_status.json").read_text(encoding="utf-8"))

    matrices = {metric: score_matrix(pairwise, metric) for metric in METRICS}
    matrix_rows = {metric: matrix_to_rows(matrix) for metric, matrix in matrices.items()}
    exp1_summary_rows = build_exp1_summary(matrices)

    claim_summary = (
        claims.groupby("condition", as_index=False)
        .agg(
            avg_claims=("claim_count", "mean"),
            avg_clusters_t05=("clusters_t0.5", "mean"),
            avg_clusters_t06=("clusters_t0.6", "mean"),
            avg_clusters_t07=("clusters_t0.7", "mean"),
            avg_clusters_t08=("clusters_t0.8", "mean"),
        )
    )
    claim_summary["condition"] = pd.Categorical(claim_summary["condition"], CONDITIONS, ordered=True)
    claim_summary = claim_summary.sort_values("condition")
    claim_rows = [
        [
            row.condition,
            fmt_float(row.avg_claims, 1),
            fmt_float(row.avg_clusters_t05, 1),
            fmt_float(row.avg_clusters_t06, 1),
            fmt_float(row.avg_clusters_t07, 1),
            fmt_float(row.avg_clusters_t08, 1),
        ]
        for row in claim_summary.itertuples(index=False)
    ]

    answer_summary = (
        answers.groupby("condition", as_index=False)
        .agg(
            questions=("question_id", "count"),
            avg_map_batches=("map_batches", "mean"),
            avg_relevant_batches=("relevant_batches", "mean"),
            avg_reduce_partials=("reduce_partials", "mean"),
        )
    )
    answer_summary["condition"] = pd.Categorical(answer_summary["condition"], CONDITIONS, ordered=True)
    answer_summary = answer_summary.sort_values("condition")
    condition_rows = [
        [
            row.condition,
            fmt_int(row.questions),
            fmt_float(row.avg_map_batches, 1),
            fmt_float(row.avg_relevant_batches, 1),
            fmt_float(row.avg_reduce_partials, 1),
        ]
        for row in answer_summary.itertuples(index=False)
    ]

    question_rows = [[item["id"], item["question"]] for item in questions]

    phase_summary = (
        calls.groupby("phase", as_index=False)
        .agg(
            calls=("phase", "count"),
            prompt_tokens=("prompt_tokens", "sum"),
            completion_tokens=("completion_tokens", "sum"),
            estimated_cost_usd=("estimated_cost_usd", "sum"),
            retries=("retry_count", "sum"),
        )
        .sort_values("estimated_cost_usd", ascending=False)
    )
    phase_rows = [
        [
            row.phase,
            fmt_int(row.calls),
            fmt_int(row.prompt_tokens),
            fmt_int(row.completion_tokens),
            fmt_usd(row.estimated_cost_usd),
            fmt_int(row.retries),
        ]
        for row in phase_summary.itertuples(index=False)
    ]

    condition_cost = calls[calls["condition"].notna()].copy()
    condition_cost = (
        condition_cost.groupby("condition", as_index=False)
        .agg(
            calls=("condition", "count"),
            prompt_tokens=("prompt_tokens", "sum"),
            completion_tokens=("completion_tokens", "sum"),
            estimated_cost_usd=("estimated_cost_usd", "sum"),
            retries=("retry_count", "sum"),
        )
    )
    condition_cost["condition"] = pd.Categorical(condition_cost["condition"], CONDITIONS, ordered=True)
    condition_cost = condition_cost.sort_values("condition")

    return {
        "pairwise": pairwise,
        "claims": claims,
        "questions": questions,
        "answers": answers,
        "calls": calls,
        "progress": progress,
        "matrices": matrices,
        "matrix_rows": matrix_rows,
        "exp1_summary_rows": exp1_summary_rows,
        "claim_summary": claim_summary,
        "claim_rows": claim_rows,
        "condition_rows": condition_rows,
        "question_rows": question_rows,
        "phase_summary": phase_summary,
        "phase_rows": phase_rows,
        "condition_cost": condition_cost,
    }


def build_appendix_rows(graph: dict[str, Any], exp: dict[str, Any]) -> dict[str, list[list[str]]]:
    entities = graph["entities"]
    relationships = graph["relationships"]
    text_units = graph["text_units"]
    communities = graph["communities"]
    reports = graph["reports"]
    settings = graph["settings_snapshot"]
    answers = exp["answers"]
    progress = exp["progress"]
    directness = exp["matrices"]["directness"]
    claim_summary = exp["claim_summary"].copy()

    entity_refs = int(entities["frequency"].sum()) if "frequency" in entities.columns else len(entities)
    gr_conditions = [c for c in CONDITIONS if c.startswith("GR-")]
    ss_vs_gr_directness = directness.loc["SS", gr_conditions].mean()
    ts_vs_gr_directness = directness.loc["TS-full", gr_conditions].mean()
    best_claim = claim_summary.sort_values("avg_claims", ascending=False).iloc[0]
    max_map_batches = answers.groupby("condition")["map_batches"].mean().to_dict()

    appendix_rows = [
        [
            "A.1 Entity/Relationship extraction",
            "LLM이 entity name/type/description과 relationship source/target/description을 구조화해 추출",
            "확인 가능",
            f"entity {fmt_int(len(entities))}개, entity reference {fmt_int(entity_refs)}개, relationship {fmt_int(len(relationships))}개 생성. `extract_graph.txt`에서 특허용 entity type을 사용했다.",
            "원논문의 graph extraction 구조는 v3에서도 재현되었고, 도메인 특화 타입으로 수정되었다.",
        ],
        [
            "A.2 Self-reflection / gleaning",
            "추출 후 누락 entity를 다시 묻는 self-reflection 반복이 entity reference 수에 영향",
            "부분 확인",
            f"v3 설정은 chunk `{settings['chunk_size']}`, overlap `{settings['chunk_overlap']}`, `max_gleanings={settings['max_gleanings']}`이다. text unit은 {fmt_int(len(text_units))}개, 총 {fmt_int(text_units['n_tokens'].sum())} tokens이다.",
            "현재 실험은 gleaning ablation이 아니라 `max_gleanings=1` 고정 실행이다. 반복 수별 성능 비교는 별도 실험이 필요하다.",
        ],
        [
            "B. Community detection example",
            "Leiden 기반 계층 community를 만들고 L0/L1 등 level별 구조를 해석",
            "확인 가능",
            f"L0-L7 community가 생성되었고, L0 {fmt_int((communities['level'] == 0).sum())}개, L1 {fmt_int((communities['level'] == 1).sum())}개, L2 {fmt_int((communities['level'] == 2).sum())}개이다. community report는 {fmt_int(len(reports))}/{fmt_int(len(communities))}개 생성되었다.",
            "논문의 community 계층 구조는 v3 데이터에서도 확인된다. 단, L3 community 1개 report만 누락되었다.",
        ],
        [
            "C. Context window selection",
            "8k/16k/32k/64k context window ablation 후 효율적인 context 크기 선택",
            "부분 확인",
            f"v3 community report 생성은 `max_input_length={settings['community_max_input_length']}`, `max_length={settings['community_max_length']}`로 실행했다. EXP 답변 map batch 평균은 GR-L0 {fmt_float(max_map_batches.get('GR-L0', 0), 1)}, GR-L1 {fmt_float(max_map_batches.get('GR-L1', 0), 1)}, GR-L2 {fmt_float(max_map_batches.get('GR-L2', 0), 1)}, TS-full {fmt_float(max_map_batches.get('TS-full', 0), 1)}이다.",
            "원논문식 context window 크기 비교는 수행하지 않았다. 다만 TS-full이 훨씬 많은 context batch를 요구한다는 비용/시간 패턴은 현재 데이터에서도 확인된다.",
        ],
        [
            "D. Example answer comparison",
            "동일 질문에 대한 조건별 답변을 4개 metric으로 pairwise 비교",
            "확인 가능",
            f"v3는 5문항 x 4 metric x 5 repeats = 100 judge calls, 2,800 pairwise comparisons를 생성했다. directness 평균은 SS vs GR {fmt_float(ss_vs_gr_directness, 1)}%, TS-full vs GR {fmt_float(ts_vs_gr_directness, 1)}%이다.",
            "현재 특허 pilot에서는 SS/TS-full이 직접성 metric에서 강하게 선택되어, GraphRAG 답변의 압축/요약 손실 가능성을 보여준다.",
        ],
        [
            "E. System prompts",
            "Element extraction, community summary, global answer generation 등 핵심 system prompt 제공",
            "확인 가능",
            f"v3 prompt 폴더에는 {fmt_int(len(graph['prompt_files']))}개 prompt가 존재한다. 핵심 파일은 `extract_graph.txt`, `community_report_graph.txt`, `global_search_map_system_prompt.txt`, `global_search_reduce_system_prompt.txt`이다.",
            "Appendix E의 prompt 구조는 현재 workspace prompt 파일로 대응 가능하며, 특허 전용 추출 기준은 `extract_graph.txt`에 반영되어 있다.",
        ],
        [
            "F. Evaluation prompts and metrics",
            "Comprehensiveness, diversity, empowerment, directness 4개 평가 기준",
            "확인 가능",
            f"v3 EXP 1은 4개 metric을 그대로 사용했고, judge JSON failure rate는 {float(progress['json_failure_rate']) * 100:.3f}%이다.",
            "평가 프롬프트 구조와 metric 정의는 구현되었다. 모델은 비용 절감을 위해 `gpt-4o-mini`를 사용했으므로 원논문 judge와 동일 조건은 아니다.",
        ],
        [
            "G. Statistical analysis",
            "125문항 x 5회 평가 결과에 Shapiro-Wilk, Wilcoxon signed-rank, Holm-Bonferroni 적용",
            "제한",
            "현재 v3는 5문항 pilot이며 judge rows는 100개이다. 표본 수가 작아 원논문식 유의성 검정을 결론 근거로 쓰지 않았다.",
            "보고서에서는 win-rate matrix와 claim proxy를 기술통계로만 해석해야 한다. 통계 검정은 125문항 이상 확장 후 적용하는 것이 맞다.",
        ],
        [
            "Experiment 2 claim analysis",
            "답변에서 factual claim을 추출하고 claim 수/cluster 수를 comprehensiveness/diversity proxy로 사용",
            "확인 가능",
            f"claim extraction은 40/40 완료되었다. 평균 claim 수 최고 조건은 `{best_claim.condition}` {fmt_float(best_claim.avg_claims, 1)}개이며, t=0.7 cluster 평균은 {fmt_float(best_claim.avg_clusters_t07, 1)}개이다.",
            "원논문식 claim 기반 보조 검증은 v3에도 적용되었지만, 1회 추출과 5문항 pilot이므로 보조 지표로만 사용한다.",
        ],
    ]

    feasible_rows = [
        ["Graph extraction", f"entity {fmt_int(len(entities))}, relationship {fmt_int(len(relationships))}, entity reference {fmt_int(entity_refs)}", "Appendix A.1 직접 확인"],
        ["Community hierarchy", f"L0-L7 생성, report completeness {fmt_int(len(reports))}/{fmt_int(len(communities))}", "Appendix B 직접 확인"],
        ["Prompt mapping", ", ".join(graph["prompt_files"][:8]) + (" ..." if len(graph["prompt_files"]) > 8 else ""), "Appendix E 직접 확인"],
        ["Judge metric", f"100 judge calls, 2,800 pairwise comparisons, JSON failure {float(progress['json_failure_rate']) * 100:.3f}%", "Appendix F 직접 확인"],
        ["Claim proxy", f"40 claim rows, 최고 평균 claim 조건 {best_claim.condition}", "Experiment 2 보조 검증"],
    ]

    limited_rows = [
        ["Self-reflection ablation", "`max_gleanings=1`로 고정했으므로 0/1/2/3회 반복 비교는 없음", "추출량 민감도 비교를 하려면 indexing 재실행 필요"],
        ["Context window ablation", "8k/16k/32k/64k 비교는 수행하지 않음", "현재는 `max_input_length=5000` 설정과 map batch 수만 확인 가능"],
        ["Statistical significance", "5문항 pilot이라 Wilcoxon/Holm-Bonferroni 검정을 적용하지 않음", "125문항 이상 확장 후 재검정 필요"],
        ["Judge model equivalence", "원논문 judge와 동일 모델 조건이 아님", "비용 때문에 `gpt-4o-mini` judge를 사용한 pilot으로 명시"],
    ]

    return {
        "appendix_rows": appendix_rows,
        "feasible_rows": feasible_rows,
        "limited_rows": limited_rows,
    }


def build_markdown(graph: dict[str, Any], exp: dict[str, Any]) -> str:
    progress = exp["progress"]
    appendix = build_appendix_rows(graph, exp)
    missing_note = "없음" if not graph["missing_rows"] else ", ".join(f"{r[0]} community {r[1]}" for r in graph["missing_rows"])
    network_data = graph.get("network_data", {})
    core_top = ", ".join(item["id"] for item in sorted(network_data.get("networks", {}).get("core", {}).get("nodes", []), key=lambda x: x.get("degree", 0), reverse=True)[:6])
    ipc_top = ", ".join(item["id"] for item in sorted(network_data.get("networks", {}).get("ipc", {}).get("nodes", []), key=lambda x: x.get("degree", 0), reverse=True)[:6])
    bridge_top = ", ".join(item["id"] for item in network_data.get("bridgeEntities", [])[:6])
    lines: list[str] = [
        "# AI 시스템 반도체 특허 GraphRAG v3 통합 보고서",
        "",
        f"HTML 보고서: `{MAIN_HTML}`",
        "",
        "## 0. 결론 요약",
        "",
        "- `workspace_patent_v3`는 v2의 전처리 개선 방향을 유지하되, GraphRAG 설정을 L0/L1 community report 생성이 가능하도록 조정해 재실험한 결과이다.",
        f"- GraphRAG indexing 결과는 community `8,167개`, community report `8,166개`이며 누락은 `{missing_note}`이다.",
        "- EXP 1/2는 GraphRAG 논문의 평가 흐름을 5문항 pilot으로 축소해 적용했다. 조건은 `GR-L0/L1/L2/L3/L4/L5`, `SS`, `TS-full` 8개이다.",
        f"- 최종 EXP 실행은 답변 `40/40`, judge `100/100`, claim extraction `40/40`을 완료했다.",
        f"- EXP 로그 기준 토큰은 input `{fmt_int(progress['prompt_tokens'])}`, output `{fmt_int(progress['completion_tokens'])}`, 추정 비용 `{fmt_usd(progress['estimated_cost_usd'])}`이다.",
        f"- 네트워크 시각화는 `{NETWORK_DASHBOARD}`에 별도 인터랙티브 대시보드로 생성했고, 본 보고서에 iframe으로 삽입했다.",
        "- 이번 pilot에서는 TS-full과 SS가 다수의 judge 비교에서 강하게 선택되었다. 이는 GraphRAG가 항상 우수하다는 결론이 아니라, 현재 특허 데이터/프롬프트/5문항 조건에서 full-source 요약과 semantic search가 더 구체적인 근거를 많이 제공했다는 신호로 해석해야 한다.",
        "",
        "## 1. v3 데이터 전처리 및 입력 구조",
        "",
        "v3 입력은 특허 원문을 그대로 넣는 방식이 아니라, 특허 식별자, 기술 분류명, IPC/CPC 설명, 정규화 출원인/권리자, 목적/솔루션 요약, 대표청구항을 하나의 `graphrag_text`로 결합한 구조이다. 이 방식은 코드형 분류값과 다국어 출원인 alias가 GraphRAG entity로 분산되는 문제를 줄이기 위한 것이다.",
        "",
        md_table(["항목", "값", "해석"], graph["dataset_rows"]),
        "",
        "### 1.1 사용 컬럼과 사용 이유",
        "",
        md_table(["컬럼", "역할", "사용 이유"], graph["preprocess_rows"]),
        "",
        "## 2. GraphRAG 설정과 추출 기준",
        "",
        md_table(
            ["구분", "v3 기준"],
            [
                ["LLM", "`openai/gpt-4o-mini` via OpenRouter, `max_tokens=2048`, `concurrent_requests=8`"],
                ["Embedding", "`openai/text-embedding-3-small`"],
                ["Input", "`input/patent_graphrag_input_v3.csv`, `text_column=graphrag_text`, `encoding=utf-8-sig`"],
                ["Chunking", "`size=1200`, `overlap=100`, `encoding_model=o200k_base`"],
                ["Entity types", "`organization`, `person`, `geo`, `technology`, `component`, `process`, `material`, `application`, `patent_class`, `product`"],
                ["Community report", "`max_input_length=5000`, `max_length=1200`"],
                ["Cluster graph", "`max_cluster_size=10`"],
            ],
        ),
        "",
        "### 2.1 Entity 기준",
        "",
        "- 조직/인물/지역 중심 기본 GraphRAG 타입에서 벗어나 특허 도메인 타입을 추가했다. 핵심 타입은 `technology`, `component`, `process`, `material`, `application`, `patent_class`, `product`이다.",
        "- 기술어, 장치, 방법, IPC/CPC/중분류/소분류 코드는 `organization`, `person`, `geo`, `event`로 분류하지 않도록 프롬프트에 명시했다.",
        "- `출원인정규화`, `현재권리자정규화`를 우선 사용해 Samsung Electronics/삼성전자처럼 alias가 분리되는 문제를 줄였다.",
        "- `AA`, `AAD`, `G06N-003/08` 같은 코드형 entity는 설명명을 함께 넣어 `patent_class`의 의미가 약해지지 않도록 했다.",
        "",
        "### 2.2 Relationship 기준",
        "",
        "- 관계는 단순 동시출현이 아니라 특허 의미를 설명해야 한다. 예: 조직이 기술을 개발/보유/출원, 기술이 구성요소를 사용/개선/가속, 분류코드가 기술/응용을 포괄, 구성요소가 프로세스나 응용을 가능하게 하는 관계.",
        "- 관계 강도는 1-10 점수로 추출하며, GraphRAG 내부에서는 중복 관계와 weight가 네트워크 중심성에 반영된다.",
        "- 너무 일반적인 `DEVICE`, `METHOD`, `SYSTEM`, `DATA`는 구체 기술구와 결합되지 않으면 제외하도록 했다.",
        "",
        "### 2.3 Community 기준",
        "",
        "- GraphRAG는 entity/relationship graph를 계층적 community로 분할하고, 각 level별 community report를 생성한다.",
        "- v3의 성공 기준은 `L0-L5` community report가 존재하는지였고, 실제로 L0/L1은 완성되었다. 단, L3에서 community 7940 report 1개가 누락되었다.",
        "- community report는 제목, 요약, 중요도 rating, 상세 findings를 포함하며, EXP 1의 GR-L0-L5 조건은 이 report level을 query-time context로 사용한다.",
        "",
        "## 3. GraphRAG indexing 결과",
        "",
        "### 3.1 Community report 완성도",
        "",
        md_table(["Level", "Communities", "Reports", "Missing", "Completeness"], graph["level_rows"]),
        "",
        "### 3.2 Entity type 분포",
        "",
        md_table(["Entity type", "Count"], graph["entity_type_rows"]),
        "",
        "### 3.3 Top entities",
        "",
        md_table(["Entity", "Type", "Frequency", "Degree", "Description"], graph["top_entity_rows"]),
        "",
        "### 3.4 Top relationships",
        "",
        md_table(["Source", "Target", "Weight", "Combined degree", "Description"], graph["top_relationship_rows"]),
        "",
        "### 3.5 Top community reports",
        "",
        md_table(["Level", "Community", "Rank", "Size", "Title", "Summary"], graph["top_report_rows"]),
        "",
        "### 3.6 GraphRAG 네트워크 시각화",
        "",
        f"인터랙티브 네트워크 대시보드: `{NETWORK_DASHBOARD}`",
        "",
        '<div class="dashboard-embed"><iframe src="../report_visualizations/graphrag_v3_network_dashboard.html" title="GraphRAG v3 Network Dashboard"></iframe></div>',
        "",
        md_table(["시각화", "Nodes", "Links", "해석 목적"], graph["network_rows"]),
        "",
        "### 3.7 네트워크 시각화 해석",
        "",
        f"- Core network는 GraphRAG가 추출한 전체 entity-relationship 중 중심성이 높은 구조를 보여준다. 현재 v3 core hub는 `{core_top}` 중심으로 형성된다.",
        f"- IPC/CPC network는 중분류/소분류 코드(AA, AAD 등)를 제외하고 순수 IPC/CPC와 기술 entity 연결만 표시한다. 핵심 분류 허브는 `{ipc_top}`로 나타난다.",
        "- Organization-technology network는 출원인/권리자가 어떤 기술·제품·부품·공정 entity와 직접 연결되는지를 보여준다. 이 축은 출원인 중심 쏠림이 실제 기술 포트폴리오와 어떻게 연결되는지 확인하는 데 사용한다.",
        "- Technology-only network는 조직과 특허분류를 제거한 뒤 기술·부품·공정·제품 entity 사이의 내부 구조를 보여준다. 기술 자체의 구성요소/방법/제품 연결을 보기 위한 view이다.",
        "- Applicant-only portfolio network는 직접 공동출원이 아니라 공유 기술 entity 기반 유사도 네트워크이다. 따라서 경쟁사/기관이 같은 기술 묶음에 얼마나 함께 노출되는지를 보는 용도이다.",
        "- Community hierarchy network는 L0-L2 parent-child 관계를 시각화한다. L0은 넓은 기술 주제, L1/L2는 더 세분화된 기술/조직/제품 묶음으로 해석한다.",
        f"- Bridge entity는 여러 L2 community를 연결하는 허브이다. 상위 bridge entity는 `{bridge_top}`이며, 이들은 기술 분류와 실제 기술 entity 사이를 이어주는 해석상 핵심 노드다.",
        "",
        "### 3.8 Bridge entities",
        "",
        md_table(["Rank", "Entity", "Type", "Bridge score", "Degree"], graph["bridge_rows"]),
        "",
        "## 4. 논문식 Experiment 1/2 설계",
        "",
        "GraphRAG 논문의 흐름을 그대로 따르되, 비용/시간 제약 때문에 125문항 전체가 아니라 5문항 pilot으로 축소했다. 질문 생성 모델은 `openai/gpt-4o`, 답변/Judge/Claim 모델은 `openai/gpt-4o-mini`를 사용했다.",
        "",
        md_table(["Question ID", "Question"], exp["question_rows"]),
        "",
        "### 4.1 조건별 답변 생성 구조",
        "",
        md_table(["Condition", "Questions", "Avg map batches", "Avg relevant batches", "Avg reduce partials"], exp["condition_rows"]),
        "",
        "### 4.2 Judge 설계",
        "",
        "- 평가 기준은 `comprehensiveness`, `diversity`, `empowerment`, `directness` 4개이다.",
        "- judge는 prompt-level metric-batch 방식이다. 즉 `질문 1개 × metric 1개 × repeat 1회`마다 8개 조건의 답변을 넣고 `C(8,2)=28`개 pairwise 비교를 한 번에 평가했다.",
        "- 전체 judge call 수는 `5문항 × 4 metric × 5 repeats = 100 calls`이고, pairwise 비교 수는 `100 × 28 = 2,800`이다.",
        "- win/loss/tie는 각각 `100/0/50`으로 점수화했고, 아래 matrix는 row condition이 column condition을 이긴 평균 win rate이다.",
        "",
        "## 5. Experiment 1 결과: LLM-as-a-Judge",
        "",
    ]

    for metric in METRICS:
        lines.extend(
            [
                f"### 5.{METRICS.index(metric) + 1} {metric}",
                "",
                md_table(["condition", *CONDITIONS], exp["matrix_rows"][metric]),
                "",
            ]
        )

    lines.extend(
        [
            "### 5.5 조건별 평균 win rate 요약",
            "",
            md_table(["Metric", "Condition", "Avg win vs all others", "Win vs SS", "Win vs TS-full"], exp["exp1_summary_rows"]),
            "",
            "### 5.6 해석",
            "",
            "- v3 pilot의 judge 결과는 level이 깊어질수록 GR-L0-L5 내부에서는 후속 level이 앞선 level보다 자주 선택되는 패턴을 보였다.",
            "- 다만 SS와 TS-full은 다수 metric에서 GraphRAG level 조건을 상대로 높은 win rate를 보였다. 이는 특허 데이터에서 5문항이 비교적 구체적인 증거/사례를 요구했고, SS/TS-full이 source text 또는 text-unit 기반 근거를 더 많이 노출했기 때문으로 해석된다.",
            "- 따라서 이번 EXP 1의 결론은 `GraphRAG가 우월하다`가 아니라 `v3 GraphRAG report level별 질의 실험이 정상 실행되었고, 현재 조건에서는 TS-full/SS가 강한 baseline으로 관찰되었다`이다.",
            "",
            "## 6. Experiment 2 결과: Claim 기반 검증",
            "",
            "Experiment 2는 각 답변에서 factual claim을 추출하고, 평균 claim 수를 comprehensiveness proxy로, claim cluster 수를 diversity proxy로 해석한다. 아래 표는 조건별 5문항 평균이다.",
            "",
            md_table(["Condition", "Avg claims", "Avg clusters t=0.5", "Avg clusters t=0.6", "Avg clusters t=0.7", "Avg clusters t=0.8"], exp["claim_rows"]),
            "",
            "### 6.1 해석",
            "",
            "- 평균 claim 수 기준으로는 `GR-L5`와 `TS-full`이 상대적으로 높다. 이는 깊은 community level 또는 full-source 요약이 더 많은 factual statement를 생성했음을 의미한다.",
            "- cluster 기준에서도 `GR-L5`와 `TS-full`이 높게 나타나 diversity proxy가 상대적으로 강하다.",
            "- 그러나 claim extraction은 judge와 달리 1회 실행이며, 5문항 pilot이므로 통계적 유의성 검정의 근거로 쓰기보다는 EXP 1의 경향을 보조 확인하는 용도로 사용해야 한다.",
            "",
            "## 7. 비용, 시간, 실패율",
            "",
            md_table(["Phase", "Calls", "Input tokens", "Output tokens", "Estimated cost", "Retries"], exp["phase_rows"]),
            "",
            md_table(
                ["항목", "값"],
                [
                    ["총 실행 시간", f"{fmt_float(progress['elapsed_sec'] / 60, 1)}분"],
                    ["총 API calls", fmt_int(progress["calls"])],
                    ["총 input tokens", fmt_int(progress["prompt_tokens"])],
                    ["총 output tokens", fmt_int(progress["completion_tokens"])],
                    ["EXP 추정 비용", fmt_usd(progress["estimated_cost_usd"])],
                    ["Retry", fmt_int(progress["retries"])],
                    ["JSON failures", fmt_int(progress["json_failures"])],
                    ["JSON failure rate", f"{float(progress['json_failure_rate']) * 100:.3f}%"],
                ],
            ),
            "",
            "## 8. 논문 Appendix 대응 검증",
            "",
            "GraphRAG 논문의 Appendix A-G를 기준으로, 현재 v3 특허 데이터에서 확인 가능한 항목과 제한되는 항목을 분리했다. 결론적으로 `Entity/Relationship 추출`, `Community 계층`, `System prompt`, `Judge metric`, `Claim 기반 보조 검증`은 현재 산출물로 확인 가능하다. 반면 `gleaning 반복 ablation`, `context window ablation`, `125문항 통계 검정`은 이번 5문항 pilot 범위에서는 확인할 수 없다.",
            "",
            "### 8.1 Appendix별 확인 결과",
            "",
            md_table(["Appendix 항목", "논문 내용", "v3 확인 여부", "현재 데이터 확인 결과", "보고서 해석"], appendix["appendix_rows"]),
            "",
            "### 8.2 현재 데이터에서 직접 확인 가능한 내용",
            "",
            md_table(["확인 항목", "v3 산출물", "대응되는 Appendix"], appendix["feasible_rows"]),
            "",
            "### 8.3 현재 데이터에서 제한되는 내용",
            "",
            md_table(["제한 항목", "현재 상태", "필요한 추가 실험"], appendix["limited_rows"]),
            "",
            "### 8.4 Appendix 기준 최종 판단",
            "",
            "- 현재 v3 보고서는 Appendix E/F의 prompt/evaluation 구조를 반영했고, Appendix A/B의 graph construction과 community hierarchy는 실제 산출물로 확인된다.",
            "- Appendix C의 핵심인 context window 선택 실험은 수행하지 않았으므로, `TS-full이 많은 context batch를 요구한다`는 운영 관찰만 가능하다.",
            "- Appendix G의 통계 분석은 125문항 이상에서 의미가 있다. 이번 결과는 pilot 보고서의 기술통계로 해석하고, 유의성 주장에는 사용하지 않는 것이 맞다.",
            "- 따라서 `Appendix 내용을 내가 분석한 데이터에서 확인할 수 있는가`에 대한 답은 `구조와 산출물 검증은 가능하지만, ablation/statistical appendix는 추가 실험 없이는 제한적`이다.",
            "",
            "## 9. 한계와 다음 단계",
            "",
            "- L3 community report 1개가 누락되었으므로 L3 조건은 완전한 level report가 아니다. 전체 규모에서는 영향이 작지만, 엄밀한 실험에서는 누락 report 재생성이 필요하다.",
            "- 질문 수가 5개이므로 원논문의 125문항 결과처럼 일반화할 수 없다.",
            "- Judge와 Claim 모델을 `gpt-4o-mini`로 낮췄기 때문에 원논문 GPT-4 계열 평가와 품질이 다를 수 있다.",
            "- TS-full은 비용이 가장 크지만 이번 pilot에서는 강한 baseline으로 나타났다. 125문항 전체 확장 시 비용/시간 문제가 가장 큰 병목이다.",
            "- 다음 단계는 질문 수 확대 전, query prompt와 GraphRAG community report의 특허 도메인 grounding을 더 강화해 SS/TS-full 대비 GraphRAG의 장점이 나타나는 질문군을 분리하는 것이다.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_markdown_to_html(markdown_text: str) -> tuple[str, str]:
    title = "GraphRAG v3 Integrated Report"
    body: list[str] = []
    toc: list[str] = []
    slug_counts: defaultdict[str, int] = defaultdict(int)
    paragraph: list[str] = []
    list_items: list[str] = []
    table_lines: list[str] = []

    def inline(text: str) -> str:
        placeholders: list[str] = []

        def stash(value: str) -> str:
            placeholders.append(value)
            return f"@@P{len(placeholders)-1}@@"

        text = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"), text)
        escaped = html.escape(text)
        escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
        for idx, value in enumerate(placeholders):
            escaped = escaped.replace(f"@@P{idx}@@", value)
        return escaped

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            body.append(f"<p>{inline(' '.join(paragraph))}</p>")
            paragraph = []

    def flush_list() -> None:
        nonlocal list_items
        if list_items:
            body.append("<ul>")
            body.extend(f"<li>{inline(item)}</li>" for item in list_items)
            body.append("</ul>")
            list_items = []

    def flush_table() -> None:
        nonlocal table_lines
        if not table_lines:
            return
        headers = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
        rows = table_lines[2:] if len(table_lines) > 1 else []
        parsed_rows = [[cell.strip().replace("<br>", "\n") for cell in row.strip("|").split("|")] for row in rows]
        body.append(html_table(headers, parsed_rows))
        table_lines = []

    for raw in markdown_text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            flush_list()
            flush_table()
            continue
        if stripped.startswith("<div ") or stripped.startswith("<iframe "):
            flush_paragraph()
            flush_list()
            flush_table()
            body.append(stripped)
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            flush_list()
            table_lines.append(stripped)
            continue
        if table_lines:
            flush_table()
        heading = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading:
            flush_paragraph()
            flush_list()
            level = len(heading.group(1))
            text = heading.group(2)
            plain = re.sub(r"`([^`]+)`", r"\1", text)
            if level == 1:
                title = plain
            base = re.sub(r"[^A-Za-z0-9가-힣]+", "-", plain).strip("-").lower() or "section"
            slug_counts[base] += 1
            slug = base if slug_counts[base] == 1 else f"{base}-{slug_counts[base]}"
            body.append(f'<h{level} id="{slug}">{inline(text)}</h{level}>')
            if level <= 3:
                toc.append(f'<a class="toc-level-{level}" href="#{slug}">{html.escape(plain)}</a>')
            continue
        if stripped.startswith("- "):
            flush_paragraph()
            list_items.append(stripped[2:].strip())
            continue
        flush_list()
        paragraph.append(stripped)
    flush_paragraph()
    flush_list()
    flush_table()
    return title, "\n".join(toc), "\n".join(body)


def chart_data(graph: dict[str, Any], exp: dict[str, Any]) -> dict[str, Any]:
    return {
        "entityTypes": graph["entity_type_chart"],
        "communityLevels": graph["community_level_chart"],
        "expMatrices": {
            metric: {
                "z": exp["matrices"][metric].round(1).values.tolist(),
                "x": CONDITIONS,
                "y": CONDITIONS,
            }
            for metric in METRICS
        },
        "claims": exp["claim_summary"].to_dict("records"),
        "phaseCosts": exp["phase_summary"].to_dict("records"),
        "conditionCosts": exp["condition_cost"].to_dict("records"),
    }


def create_html(markdown_text: str, graph: dict[str, Any], exp: dict[str, Any]) -> str:
    title, toc, body = render_markdown_to_html(markdown_text)
    data_json = json.dumps(chart_data(graph, exp), ensure_ascii=False)
    chart_block = """
<section class="interactive-block">
  <h2 id="interactive-dashboard">Interactive Dashboard</h2>
  <p>아래 차트는 정적 이미지가 아니라 Plotly 기반 인터랙티브 차트이다. hover, zoom, legend toggle을 사용할 수 있다.</p>
  <div class="chart-grid">
    <div class="chart-card"><h3>Entity Type Distribution</h3><div id="entityTypeChart"></div></div>
    <div class="chart-card"><h3>Community Report Completeness</h3><div id="communityLevelChart"></div></div>
  </div>
  <div class="chart-card wide"><h3>Experiment 1 Win-rate Heatmaps</h3><div class="heatmap-grid" id="heatmapGrid"></div></div>
  <div class="chart-grid">
    <div class="chart-card"><h3>Experiment 2 Claims / Clusters</h3><div id="claimChart"></div></div>
    <div class="chart-card"><h3>Cost by Phase</h3><div id="phaseCostChart"></div></div>
  </div>
</section>
"""
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root {{
  --hyu-blue: {HYU_BLUE};
  --hyu-sky: {HYU_SKY};
  --hyu-red: {HYU_RED};
  --ink: {INK};
  --muted: #667085;
  --line: #d8e2f3;
  --bg: #ffffff;
  --soft: #f5f9ff;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: Pretendard, "Apple SD Gothic Neo", "Noto Sans KR", -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
  background: #fff;
}}
.hero {{
  background: linear-gradient(135deg, var(--hyu-blue), #0a4f93 58%, var(--hyu-sky));
  color: #fff;
  padding: 34px 42px;
}}
.hero h1 {{ margin: 0; font-size: 34px; letter-spacing: -.04em; }}
.hero p {{ margin: 10px 0 0; color: #e6f2ff; }}
.layout {{
  display: grid;
  grid-template-columns: 310px minmax(0, 1fr);
  gap: 26px;
  max-width: 1520px;
  margin: 0 auto;
  padding: 28px;
}}
nav {{
  position: sticky;
  top: 18px;
  align-self: start;
  max-height: calc(100vh - 36px);
  overflow: auto;
  border: 1px solid var(--line);
  border-radius: 22px;
  padding: 20px;
  background: #fff;
  box-shadow: 0 18px 45px rgba(0,52,120,.08);
}}
nav strong {{ display: block; color: var(--hyu-blue); margin-bottom: 12px; }}
nav a {{ display: block; color: #344054; text-decoration: none; padding: 6px 0; line-height: 1.35; }}
nav a:hover {{ color: var(--hyu-red); }}
.toc-level-2 {{ padding-left: 10px; font-size: 14px; }}
.toc-level-3 {{ padding-left: 24px; font-size: 13px; color: var(--muted); }}
main {{
  min-width: 0;
  border: 1px solid var(--line);
  border-radius: 26px;
  padding: 42px 50px;
  background: #fff;
  box-shadow: 0 22px 60px rgba(0,52,120,.08);
}}
h1 {{ font-size: 38px; line-height: 1.16; letter-spacing: -.045em; margin-top: 0; }}
h2 {{ margin-top: 54px; padding-top: 18px; border-top: 2px solid var(--line); color: var(--hyu-blue); letter-spacing: -.03em; }}
h3 {{ margin-top: 32px; color: #19395f; }}
p, li {{ font-size: 16px; line-height: 1.76; }}
code {{ background: #eef4ff; color: #103767; padding: 2px 6px; border-radius: 7px; }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 16px; margin: 18px 0 28px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 10px 12px; border-bottom: 1px solid #e8eef8; text-align: left; vertical-align: top; white-space: pre-line; }}
th {{ background: var(--hyu-blue); color: #fff; font-weight: 800; }}
tr:last-child td {{ border-bottom: none; }}
.interactive-block {{ margin-top: 58px; }}
.dashboard-embed {{ margin: 18px 0 28px; border: 1px solid var(--line); border-radius: 22px; overflow: hidden; background: #fff; box-shadow: 0 16px 42px rgba(0,52,120,.08); }}
.dashboard-embed iframe {{ display: block; width: 100%; height: 860px; border: 0; }}
.chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin: 18px 0; }}
.chart-card {{ border: 1px solid var(--line); border-radius: 20px; background: var(--soft); padding: 16px; min-height: 430px; }}
.chart-card h3 {{ margin: 0 0 10px; color: var(--hyu-blue); }}
.chart-card.wide {{ margin: 18px 0; }}
.heatmap-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
.heatmap {{ min-height: 420px; background: #fff; border-radius: 16px; border: 1px solid #e7edf8; }}
@media (max-width: 1000px) {{
  .layout {{ display: block; padding: 16px; }}
  nav {{ position: static; margin-bottom: 18px; }}
  main {{ padding: 26px 20px; }}
  .chart-grid, .heatmap-grid {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<header class="hero">
  <h1>{html.escape(title)}</h1>
  <p>workspace_patent_v3 GraphRAG indexing 결과와 논문식 EXP 1/2 pilot 결과 통합본</p>
</header>
<div class="layout">
  <nav><strong>목차</strong>{toc}<a class="toc-level-2" href="#interactive-dashboard">Interactive Dashboard</a></nav>
  <main>
    {body}
    {chart_block}
  </main>
</div>
<script>
const DATA = {data_json};
const layoutBase = {{
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "#fff",
  font: {{family: "Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif", color: "{INK}"}},
  margin: {{l: 80, r: 30, t: 30, b: 80}}
}};
Plotly.newPlot("entityTypeChart", [{{
  type: "bar",
  x: DATA.entityTypes.map(d => d.count),
  y: DATA.entityTypes.map(d => d.type),
  orientation: "h",
  marker: {{color: "{HYU_BLUE}"}},
  hovertemplate: "%{{y}}: %{{x:,}}<extra></extra>"
}}], {{...layoutBase, yaxis: {{autorange: "reversed"}}, xaxis: {{title: "count"}}}}, {{responsive:true}});
Plotly.newPlot("communityLevelChart", [
  {{type:"bar", name:"Communities", x: DATA.communityLevels.map(d=>d.level), y: DATA.communityLevels.map(d=>d.communities), marker:{{color:"{HYU_BLUE}"}}}},
  {{type:"bar", name:"Reports", x: DATA.communityLevels.map(d=>d.level), y: DATA.communityLevels.map(d=>d.reports), marker:{{color:"{HYU_SKY}"}}}}
], {{...layoutBase, barmode:"group", yaxis:{{title:"count"}}}}, {{responsive:true}});
const grid = document.getElementById("heatmapGrid");
for (const metric of Object.keys(DATA.expMatrices)) {{
  const div = document.createElement("div");
  div.className = "heatmap";
  grid.appendChild(div);
  const m = DATA.expMatrices[metric];
  Plotly.newPlot(div, [{{
    type:"heatmap",
    x:m.x,
    y:m.y,
    z:m.z,
    zmin:0,
    zmax:100,
    colorscale:[[0,"#f7fbff"],[0.5,"#9ecae1"],[1,"#003478"]],
    text:m.z.map(row => row.map(v => `${{Math.round(v)}}%`)),
    texttemplate:"%{{text}}",
    hovertemplate:"row=%{{y}}<br>col=%{{x}}<br>win=%{{z:.1f}}%<extra></extra>"
  }}], {{...layoutBase, title: metric, xaxis:{{side:"top"}}, yaxis:{{autorange:"reversed"}}}}, {{responsive:true}});
}}
Plotly.newPlot("claimChart", [
  {{type:"bar", name:"Avg claims", x: DATA.claims.map(d=>d.condition), y: DATA.claims.map(d=>d.avg_claims), marker:{{color:"{HYU_BLUE}"}}}},
  {{type:"bar", name:"Avg clusters t=0.7", x: DATA.claims.map(d=>d.condition), y: DATA.claims.map(d=>d.avg_clusters_t07), marker:{{color:"{HYU_RED}"}}}}
], {{...layoutBase, barmode:"group", yaxis:{{title:"average count"}}}}, {{responsive:true}});
Plotly.newPlot("phaseCostChart", [{{
  type:"bar",
  x: DATA.phaseCosts.map(d=>d.phase),
  y: DATA.phaseCosts.map(d=>d.estimated_cost_usd),
  marker:{{color:"{HYU_BLUE}"}},
  hovertemplate:"%{{x}}: $%{{y:.4f}}<extra></extra>"
}}], {{...layoutBase, yaxis:{{title:"estimated USD"}}}}, {{responsive:true}});
</script>
</body>
</html>
"""


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if NETWORK_BUILDER.exists():
        subprocess.run([sys.executable, str(NETWORK_BUILDER)], check=True)
    graph = build_graph_stats()
    exp = build_exp_stats()
    markdown_text = build_markdown(graph, exp)
    html_text = create_html(markdown_text, graph, exp)
    for path in [MAIN_MD, INTEGRATED_MD]:
        path.write_text(markdown_text, encoding="utf-8")
    for path in [MAIN_HTML, INTEGRATED_HTML]:
        path.write_text(html_text, encoding="utf-8")
    print(f"wrote {MAIN_MD}")
    print(f"wrote {MAIN_HTML}")
    print(f"wrote {INTEGRATED_MD}")
    print(f"wrote {INTEGRATED_HTML}")


if __name__ == "__main__":
    main()
