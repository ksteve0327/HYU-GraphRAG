#!/usr/bin/env python3
"""Build a paper Section 4/5 + Appendix implementation report for workspace_patent_v3."""

from __future__ import annotations

import html
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import tiktoken


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
OUTPUT_DIR = ROOT / "output"
EXP_DIR = ROOT / "experiments" / "paper_exp12_v3"
SMOKE_DIR = ROOT / "experiments" / "query_smoke_test"
INPUT_CSV = ROOT / "input" / "patent_graphrag_input_v3.csv"
PROMPT_DIR = ROOT / "prompts"
PILOT_PATH = EXP_DIR / "run_pilot.py"

REPORT_MD = REPORT_DIR / "graphrag_paper_section45_appendix_report.md"
REPORT_HTML = REPORT_DIR / "graphrag_paper_section45_appendix_report.html"

CONDITIONS = ["GR-L0", "GR-L1", "GR-L2", "GR-L3", "GR-L4", "GR-L5", "SS", "TS-full"]
GRAPH_LEVELS = {"GR-L0": 0, "GR-L1": 1, "GR-L2": 2, "GR-L3": 3, "GR-L4": 4, "GR-L5": 5}
METRICS = ["comprehensiveness", "diversity", "empowerment", "directness"]
THRESHOLDS = ["0.5", "0.6", "0.7", "0.8"]
HYU_BLUE = "#003478"
HYU_SKY = "#00A5E5"
HYU_RED = "#C8102E"
INK = "#182235"


def clean(value: Any, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text and text not in {"nan", "None", "NaN"} else default


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def fmt_float(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return ""
    if digits == 0:
        return f"{number:,.0f}"
    return f"{number:,.{digits}f}".rstrip("0").rstrip(".")


def fmt_usd(value: Any) -> str:
    try:
        return f"${float(value):,.4f}"
    except (TypeError, ValueError):
        return str(value)


def short(text: Any, limit: int = 140) -> str:
    value = re.sub(r"\s+", " ", clean(text)).strip()
    return value if len(value) <= limit else value[: limit - 1] + "…"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(cell).replace("\n", "<br>").replace("|", "\\|") for cell in row) + " |")
    return "\n".join(out)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_pilot_module() -> Any:
    spec = importlib.util.spec_from_file_location("paper_exp12_v3_runner_for_report", PILOT_PATH)
    if not spec or not spec.loader:
        raise RuntimeError(f"Cannot load {PILOT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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
                scores.append(float(item.score_a if item.condition_a == row_cond else item.score_b))
            values[row_cond][col_cond] = sum(scores) / len(scores) if scores else float("nan")
    return pd.DataFrame(values).T[CONDITIONS]


def matrix_rows(matrix: pd.DataFrame) -> list[list[str]]:
    return [[idx] + [fmt_float(row[col], 0) for col in CONDITIONS] for idx, row in matrix.iterrows()]


def build_context_stats(data: dict[str, pd.DataFrame], answers: pd.DataFrame) -> tuple[list[list[str]], dict[str, Any]]:
    tokenizer = tiktoken.get_encoding("o200k_base")
    pilot = load_pilot_module()
    batches = pilot.build_condition_batches(data, tokenizer)
    rows: list[list[str]] = []
    token_counts: dict[str, int] = {}
    unit_counts: dict[str, int] = {}

    for condition, level in GRAPH_LEVELS.items():
        selected = pilot.select_reports_for_level(data["reports"], data["communities"], level)
        tokens = int(sum(len(tokenizer.encode(clean(summary))) for summary in selected["summary"].fillna("")))
        unit_counts[condition] = len(selected)
        token_counts[condition] = tokens

    token_counts["TS-full"] = int(data["text_units"]["n_tokens"].sum())
    unit_counts["TS-full"] = len(data["text_units"])
    token_counts["SS"] = 12_000
    unit_counts["SS"] = 25

    max_tokens = max(token_counts[c] for c in ["GR-L0", "GR-L1", "GR-L2", "GR-L3", "GR-L4", "GR-L5", "TS-full"])
    answer_batches = answers.groupby("condition")["map_batches"].mean().to_dict() if not answers.empty else {}
    for condition in CONDITIONS:
        if condition == "SS":
            note = "질문별 top-25 vector retrieval, 최대 context 기준"
            batches_count = "1 retrieval context"
        else:
            note = "community summary" if condition.startswith("GR-") else "source text unit"
            batches_count = fmt_float(answer_batches.get(condition, len(batches.get(condition, []))), 1)
        rows.append(
            [
                condition,
                fmt_int(unit_counts[condition]),
                fmt_int(token_counts[condition]),
                f"{token_counts[condition] / max_tokens * 100:.2f}%",
                batches_count,
                note,
            ]
        )
    return rows, {"token_counts": token_counts, "unit_counts": unit_counts, "batches": {k: len(v) for k, v in batches.items()}}


def build_alignment(pairwise: pd.DataFrame, claims: pd.DataFrame) -> list[list[str]]:
    claim_lookup = claims.set_index(["question_id", "condition"]).to_dict("index")
    rows: list[list[str]] = []

    def label(a_score: float, b_score: float) -> str:
        if a_score > b_score:
            return "a"
        if b_score > a_score:
            return "b"
        return "tie"

    for metric in ["comprehensiveness", "diversity"]:
        thresholds = ["claim_count"] if metric == "comprehensiveness" else [f"clusters_t{t}" for t in THRESHOLDS]
        grouped = (
            pairwise[pairwise["metric"] == metric]
            .groupby(["question_id", "condition_a", "condition_b"], as_index=False)
            .agg(score_a=("score_a", "sum"), score_b=("score_b", "sum"))
        )
        for claim_col in thresholds:
            total = 0
            matched = 0
            skipped = 0
            for item in grouped.itertuples(index=False):
                llm_label = label(float(item.score_a), float(item.score_b))
                if llm_label == "tie":
                    skipped += 1
                    continue
                a_claim = claim_lookup.get((item.question_id, item.condition_a), {}).get(claim_col)
                b_claim = claim_lookup.get((item.question_id, item.condition_b), {}).get(claim_col)
                if a_claim is None or b_claim is None:
                    skipped += 1
                    continue
                claim_label = label(float(a_claim), float(b_claim))
                total += 1
                if llm_label == claim_label:
                    matched += 1
            rows.append(
                [
                    metric,
                    claim_col.replace("clusters_t", "cluster threshold "),
                    fmt_int(total),
                    fmt_int(matched),
                    f"{matched / total * 100:.1f}%" if total else "n/a",
                    fmt_int(skipped),
                ]
            )
    return rows


def answer_condition_label(condition: str) -> str:
    labels = {
        "GR-L0": "C0 / GR-L0",
        "GR-L1": "C1 / GR-L1",
        "GR-L2": "C2 / GR-L2",
        "GR-L3": "C3 확장 / GR-L3",
        "GR-L4": "C3 확장 / GR-L4",
        "GR-L5": "C3 확장 / GR-L5",
        "SS": "SS",
        "TS-full": "TS / TS-full",
    }
    return labels.get(condition, condition)


def answer_to_markdown_lines(answer: Any) -> list[str]:
    """Normalize generated answer markdown so it nests safely inside this report."""
    text = clean(answer)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return ["답변 없음"]
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        heading = re.match(r"^\s*#{1,6}\s+(.+)$", line)
        if heading:
            lines.append(f"**{heading.group(1).strip()}**")
        else:
            lines.append(line)
    return lines


def build_condition_answer_sections(answers: pd.DataFrame, questions: list[dict[str, str]]) -> list[str]:
    if answers.empty:
        return ["답변 산출물이 없습니다."]
    answer_map = {
        (str(row.question_id), str(row.condition)): row
        for row in answers.itertuples(index=False)
    }
    sections: list[str] = []
    for question in questions:
        qid = question["id"]
        sections.extend([f"##### {qid}. {question['question']}", ""])
        for condition in CONDITIONS:
            row = answer_map.get((qid, condition))
            sections.extend([f"###### {answer_condition_label(condition)}", ""])
            if row is None:
                sections.extend(["답변 없음", ""])
                continue
            sections.append(
                f"- map batches: `{getattr(row, 'map_batches', '')}`, relevant batches: `{getattr(row, 'relevant_batches', '')}`, reduce partials: `{getattr(row, 'reduce_partials', '')}`"
            )
            sections.append("")
            sections.extend(answer_to_markdown_lines(getattr(row, "answer", "")))
            sections.append("")
    return sections


def build_report_data() -> dict[str, Any]:
    input_df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    data = {
        "reports": pd.read_parquet(OUTPUT_DIR / "community_reports.parquet"),
        "communities": pd.read_parquet(OUTPUT_DIR / "communities.parquet"),
        "text_units": pd.read_parquet(OUTPUT_DIR / "text_units.parquet"),
        "entities": pd.read_parquet(OUTPUT_DIR / "entities.parquet"),
        "relationships": pd.read_parquet(OUTPUT_DIR / "relationships.parquet"),
    }
    answers = pd.DataFrame(read_jsonl(EXP_DIR / "answers.jsonl"))
    pairwise = pd.read_csv(EXP_DIR / "pairwise_scores.csv")
    claims = pd.read_csv(EXP_DIR / "claim_metrics.csv")
    progress = json.loads((EXP_DIR / "progress_status.json").read_text(encoding="utf-8"))
    questions = json.loads((EXP_DIR / "questions.json").read_text(encoding="utf-8"))
    smoke_summary = pd.read_csv(SMOKE_DIR / "query_smoke_summary.csv") if (SMOKE_DIR / "query_smoke_summary.csv").exists() else pd.DataFrame()
    smoke_status = json.loads((SMOKE_DIR / "progress_status.json").read_text(encoding="utf-8")) if (SMOKE_DIR / "progress_status.json").exists() else {}

    level_rows = []
    for level in sorted(data["communities"]["level"].unique()):
        comm_count = int((data["communities"]["level"] == level).sum())
        report_count = int((data["reports"]["level"] == level).sum())
        level_rows.append(
            [
                f"L{int(level)}",
                fmt_int(comm_count),
                fmt_int(report_count),
                fmt_int(comm_count - report_count),
                f"{report_count / comm_count * 100:.2f}%" if comm_count else "0%",
            ]
        )

    context_rows, context_meta = build_context_stats(data, answers)
    matrices = {metric: score_matrix(pairwise, metric) for metric in METRICS}
    matrix_table_rows = {metric: matrix_rows(matrix) for metric, matrix in matrices.items()}

    exp1_summary_rows = []
    for metric, matrix in matrices.items():
        for condition in CONDITIONS:
            others = [c for c in CONDITIONS if c != condition]
            exp1_summary_rows.append(
                [
                    metric,
                    condition,
                    fmt_float(matrix.loc[condition, others].mean(), 1),
                    "" if condition == "SS" else fmt_float(matrix.loc[condition, "SS"], 1),
                    "" if condition == "TS-full" else fmt_float(matrix.loc[condition, "TS-full"], 1),
                ]
            )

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

    sample_judgement = read_jsonl(EXP_DIR / "judgements.jsonl")[0]
    sample_rows = [
        [
            comp["a"],
            comp["b"],
            comp["winner"],
            short(comp.get("reasoning", ""), 120),
        ]
        for comp in sample_judgement.get("comparisons", [])[:8]
    ]

    prompt_rows = [
        ["Entity/relationship extraction", "extract_graph.txt", "Appendix A/E", "특허 도메인 entity type과 관계 기준"],
        ["Community report", "community_report_graph.txt, community_report_text.txt", "Appendix B/E", "community summary 생성"],
        ["Global answer map/reduce", "global_search_map_system_prompt.txt, global_search_reduce_system_prompt.txt", "Appendix C/E", "community answer와 final global answer"],
        ["Evaluation metric", "run_pilot.py judge_prompt", "Appendix F", "4개 metric pairwise judge"],
        ["Claim extraction", "run_pilot.py claim_prompt", "Experiment 2", "factual claim 분해와 cluster proxy"],
    ]

    return {
        "input_df": input_df,
        "data": data,
        "answers": answers,
        "pairwise": pairwise,
        "claims": claims,
        "progress": progress,
        "questions": questions,
        "smoke_summary": smoke_summary,
        "smoke_status": smoke_status,
        "level_rows": level_rows,
        "context_rows": context_rows,
        "context_meta": context_meta,
        "matrices": matrices,
        "matrix_table_rows": matrix_table_rows,
        "exp1_summary_rows": exp1_summary_rows,
        "claim_rows": claim_rows,
        "claim_summary": claim_summary,
        "alignment_rows": build_alignment(pairwise, claims),
        "sample_rows": sample_rows,
        "prompt_rows": prompt_rows,
    }


def build_markdown(bundle: dict[str, Any]) -> str:
    data = bundle["data"]
    progress = bundle["progress"]
    smoke_summary = bundle["smoke_summary"]
    smoke_status = bundle["smoke_status"]
    entity_refs = int(data["entities"]["frequency"].sum()) if "frequency" in data["entities"].columns else len(data["entities"])
    relationship_weight = float(data["relationships"]["weight"].sum()) if "weight" in data["relationships"].columns else 0
    smoke_pass = int(smoke_summary["pass"].sum()) if not smoke_summary.empty else 0
    smoke_total = len(smoke_summary) if not smoke_summary.empty else 0

    dataset_rows = [
        ["Corpus", "AI 시스템 반도체 특허", "논문 4.1.1의 dataset 설명에 대응"],
        ["Documents", fmt_int(len(bundle["input_df"])), "GraphRAG 입력 CSV row"],
        ["Text chunks", fmt_int(len(data["text_units"])), "v3 chunk size 1,200 / overlap 100"],
        ["Text chunk tokens", fmt_int(data["text_units"]["n_tokens"].sum()), f"평균 {fmt_float(data['text_units']['n_tokens'].mean(), 1)} tokens"],
        ["Graph nodes", fmt_int(len(data["entities"])), "GraphRAG entity"],
        ["Entity references", fmt_int(entity_refs), "entity frequency 합계"],
        ["Graph edges", fmt_int(len(data["relationships"])), "GraphRAG relationship"],
        ["Relationship weight sum", fmt_float(relationship_weight, 0), "relationship weight 합계"],
        ["Communities / reports", f"{fmt_int(len(data['communities']))} / {fmt_int(len(data['reports']))}", "계층 community와 report"],
    ]

    condition_rows = [
        ["C0", "GR-L0", "root-level community reports", "논문 C0보다 확장된 v3 L0"],
        ["C1", "GR-L1", "high-level community reports", "논문 C1에 가장 직접 대응"],
        ["C2", "GR-L2", "intermediate community reports", "논문 C2 대응"],
        ["C3", "GR-L3/L4/L5", "lower-level community reports", "v3는 low-level을 L3-L5로 세분화"],
        ["TS", "TS-full", "source text map-reduce baseline", "text unit 전체를 map-reduce"],
        ["SS", "SS", "semantic search baseline", "embedding retrieval top chunks"],
    ]

    question_rows = [[q["id"], q["question"]] for q in bundle["questions"]]

    appendix_rows = [
        ["A. Entity/relationship extraction", "구현", f"entity {fmt_int(len(data['entities']))}, relationship {fmt_int(len(data['relationships']))}, max_gleanings=1", "추출량 ablation은 미수행"],
        ["B. Community detection", "구현", f"L0-L7 생성, reports {fmt_int(len(data['reports']))}/{fmt_int(len(data['communities']))}", "L3 report 1개 누락"],
        ["C. Context window selection", "부분 구현", "원논문 8k ablation 대신 v3 답변 context 12k, community report max_input_length 5k", "8k/16k/32k/64k 비교는 미수행"],
        ["D. Example answer comparison", "구현", "judge reasoning과 pairwise winner 로그 저장", "아래 sample judge table로 확인"],
        ["E. System prompts", "구현", "prompt 파일과 run_pilot prompt 함수로 대응", "특허 도메인 entity type으로 수정"],
        ["F. Evaluation prompts", "구현", "4 metrics, 100 judge calls, 2,800 pairwise comparisons", "JSON failure 0.05%"],
        ["G. Statistical analysis", "제한", "5문항 pilot이라 Wilcoxon/Holm-Bonferroni 미적용", "기술통계로만 해석"],
    ]

    smoke_rows: list[list[Any]] = []
    if not smoke_summary.empty:
        for _, row in smoke_summary.iterrows():
            smoke_rows.append(
                [
                    row["id"],
                    row["condition"],
                    row["pass"],
                    row["chars"],
                    row["references"],
                    row["relevant_batches"],
                    row["reduce_partials"],
                ]
            )

    lines = [
        "# GraphRAG 논문 4장/5장/Appendix v3 데이터 구현 보고서",
        "",
        f"HTML 보고서: `{REPORT_HTML}`",
        "",
        "## 0. 구현 결론",
        "",
        "- 논문 4장 `Analysis` 구조는 v3 데이터에 맞춰 `Dataset`, `Conditions`, `Configuration`, `Experiment 2 claim analysis`로 재구현했다.",
        "- 논문 5장 `Results` 구조는 v3 graph 규모, context unit/token table, Experiment 1 win-rate heatmap/table, Experiment 2 claim/cluster table로 재작성했다.",
        "- Appendix A/B/D/E/F는 현재 데이터와 산출물로 구현·검증 가능하다.",
        "- Appendix C의 context-window ablation과 Appendix G의 통계 검정은 현재 5문항 pilot 범위에서는 그대로 재현하지 않고 제한 사항으로 명시했다.",
        f"- EXP 1/2 실행 로그 기준 API calls `{fmt_int(progress['calls'])}`, input/output tokens `{fmt_int(progress['prompt_tokens'])}` / `{fmt_int(progress['completion_tokens'])}`, 추정 비용 `{fmt_usd(progress['estimated_cost_usd'])}`이다.",
        "",
        "## 4. Analysis: v3 데이터 구현",
        "",
        "### 4.1 Experiment 1",
        "",
        "#### 4.1.1 Dataset",
        "",
        md_table(["항목", "v3 값", "논문 구조 대응"], dataset_rows),
        "",
        "#### 4.1.2 Conditions",
        "",
        md_table(["논문 조건", "v3 조건", "구현 방식", "해석"], condition_rows),
        "",
        "#### 4.1.3 Configuration",
        "",
        md_table(
            ["항목", "v3 구현값", "논문과의 차이"],
            [
                ["Question count", "5문항 pilot", "논문은 125문항"],
                ["Question generation", "`openai/gpt-4o`", "논문은 personas/tasks 기반 K=N=M=5"],
                ["Answer/Judge/Claim model", "`openai/gpt-4o-mini`", "원논문 GPT-4 계열 평가와 동일 조건 아님"],
                ["Answer context", "12K token map/reduce context", "논문은 8K context 기준"],
                ["Chunking", "1,200 tokens, overlap 100", "논문 실험 설명은 600-token chunks"],
                ["Judge repeats", "5 repeats", "논문 반복 수와 동일"],
                ["Scoring", "win=100, tie=50, loss=0", "논문 Appendix G와 동일"],
            ],
        ),
        "",
        "#### 4.1.4 질문 세트",
        "",
        md_table(["ID", "Question"], question_rows),
        "",
        "#### 4.1.5 질문별 논문 조건 답변",
        "",
        "아래는 4.1.4의 5개 질문에 대해 논문 조건에 대응되는 v3 조건별 실제 생성 답변이다. `C0-C2`는 `GR-L0-L2`, `C3`는 v3에서 더 세분화된 `GR-L3-L5`, `TS`는 `TS-full`, `SS`는 semantic search baseline에 대응한다.",
        "",
        *build_condition_answer_sections(bundle["answers"], bundle["questions"]),
        "",
        "### 4.2 Experiment 2",
        "",
        "논문 4.2와 동일하게 답변에서 factual claim을 추출하고, 평균 claim 수를 comprehensiveness proxy로, claim cluster 수를 diversity proxy로 사용했다. v3는 8개 조건 x 5문항 = 40개 답변에 대해 claim extraction을 완료했다.",
        "",
        "## 5. Results: v3 데이터 결과",
        "",
        "### 5.1 Graph indexing 결과",
        "",
        md_table(["Level", "Communities", "Reports", "Missing", "Completeness"], bundle["level_rows"]),
        "",
        "### 5.2 Table 2 대응: context units, tokens, map batches",
        "",
        md_table(["Condition", "Units", "Tokens", "% Max", "Avg map batches", "Context source"], bundle["context_rows"]),
        "",
        "핵심 해석: `TS-full`은 source text 전체를 대상으로 하므로 token/context 비용이 가장 크다. `GR-L0/L1`은 훨씬 적은 context units로 global answer를 생성할 수 있어 논문이 강조한 효율성 장점은 v3에서도 확인된다. 단, 이번 pilot의 품질 평가에서는 SS/TS-full이 강한 baseline으로 나타났다.",
        "",
        "### 5.3 Figure 2 대응: Experiment 1 win-rate heatmaps",
        "",
        "아래 표들은 row condition이 column condition을 이긴 평균 win rate이다. HTML 보고서 하단에는 동일 수치의 인터랙티브 heatmap을 넣었다.",
        "",
    ]

    for metric in METRICS:
        lines.extend([f"#### 5.3.{METRICS.index(metric)+1} {metric}", "", md_table(["row beats col", *CONDITIONS], bundle["matrix_table_rows"][metric]), ""])

    lines.extend(
        [
            "### 5.4 Experiment 1 요약",
            "",
            md_table(["Metric", "Condition", "Avg win vs all", "Win vs SS", "Win vs TS-full"], bundle["exp1_summary_rows"]),
            "",
            "v3 pilot에서는 원논문과 달리 GraphRAG 조건이 SS/TS-full을 일관되게 이기지는 못했다. 특히 SS와 TS-full은 구체 특허 사례와 source text 근거를 더 많이 보존해 directness와 comprehensiveness에서 강하게 평가되었다. 반면 GraphRAG level 내부에서는 L0보다 L3-L5가 더 세부적인 답변을 생성하는 경향이 있다.",
            "",
            "### 5.5 Table 3 대응: average number of claims",
            "",
            md_table(["Condition", "Avg claims", "Avg clusters t=0.5", "Avg clusters t=0.6", "Avg clusters t=0.7", "Avg clusters t=0.8"], bundle["claim_rows"]),
            "",
            "### 5.6 Table 4 대응: claim cluster diversity",
            "",
            "Table 4의 distance threshold별 cluster 수를 v3 조건별 평균으로 계산했다. 현재 데이터에서는 `GR-L5`와 `TS-full`이 claim 수와 cluster 수에서 상대적으로 높게 나타난다.",
            "",
            "### 5.7 LLM judge와 claim metric 정합성",
            "",
            md_table(["Metric", "Claim metric", "Compared pairs", "Matches", "Match rate", "Skipped"], bundle["alignment_rows"]),
            "",
            "원논문은 LLM judge 결과와 claim-based metric의 방향성 일치를 확인했다. v3에서는 표본이 5문항이라 통계적 결론은 내리지 않고, judge 선호와 claim proxy가 얼마나 같은 방향을 가리키는지만 기술통계로 제시한다.",
            "",
            "## Appendix 구현",
            "",
            "### Appendix A-G 구현 여부",
            "",
            md_table(["Appendix", "v3 구현 여부", "현재 데이터 확인 결과", "제한"], appendix_rows),
            "",
            "### Appendix D 대응: sample LLM answer comparison",
            "",
            "아래는 Q1/comprehensiveness/repeat1의 일부 pairwise judge 결과이다. 논문 Appendix D의 예시 평가 구조처럼 두 조건을 비교하고 winner와 reasoning을 남긴다.",
            "",
            md_table(["A", "B", "Winner", "Reasoning"], bundle["sample_rows"]),
            "",
            "### Appendix E/F 대응: prompt and metric mapping",
            "",
            md_table(["구현 요소", "v3 파일/함수", "논문 Appendix", "역할"], bundle["prompt_rows"]),
            "",
            "### 추가 답변 정상성 확인: 10개 예시 쿼리 smoke test",
            "",
            f"별도 smoke test에서 `GR-L1` 조건으로 10개 예시 쿼리를 실행했다. 결과는 `{smoke_pass}/{smoke_total}` 통과이며, API calls `{fmt_int(smoke_status.get('calls', 0))}`, input/output tokens `{fmt_int(smoke_status.get('prompt_tokens', 0))}` / `{fmt_int(smoke_status.get('completion_tokens', 0))}`, 추정 비용 `{fmt_usd(smoke_status.get('estimated_cost_usd', 0))}`이다.",
            "",
            md_table(["ID", "Condition", "Pass", "Chars", "References", "Relevant batches", "Reduce partials"], smoke_rows) if smoke_rows else "Smoke test result not available.",
            "",
            "## 결론",
            "",
            "- 논문 4장과 5장의 실험 구조는 v3 특허 데이터로 구현되어 결과 산출까지 완료되었다.",
            "- Appendix 중 prompt, judge, claim extraction, community hierarchy는 현재 데이터로 직접 검증 가능하다.",
            "- 원논문과 동일한 강한 성능 결론을 주장하려면 125문항 이상으로 확장하고 Appendix G의 통계 검정을 수행해야 한다.",
            "- 현재 보고서는 `논문 구조 재현 + 5문항 pilot 결과 해석 + Appendix 구현 가능성 검증`으로 보는 것이 정확하다.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_markdown(markdown: str) -> tuple[str, str, str]:
    title = "GraphRAG Paper Section 4/5 Appendix Report"
    toc: list[str] = []
    body: list[str] = []
    paragraph: list[str] = []
    table_lines: list[str] = []
    list_items: list[str] = []
    slug_counts: defaultdict[str, int] = defaultdict(int)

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
        rows = [[cell.strip().replace("<br>", "\n") for cell in row.strip("|").split("|")] for row in table_lines[2:]]
        body.append('<div class="table-wrap"><table><thead><tr>')
        body.extend(f"<th>{inline(h)}</th>" for h in headers)
        body.append("</tr></thead><tbody>")
        for row in rows:
            body.append("<tr>")
            body.extend(f"<td>{inline(cell)}</td>" for cell in row)
            body.append("</tr>")
        body.append("</tbody></table></div>")
        table_lines = []

    for raw in markdown.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            flush_list()
            flush_table()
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
            if level == 1:
                title = text
            plain = re.sub(r"`([^`]+)`", r"\1", text)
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


def create_html(markdown: str, bundle: dict[str, Any]) -> str:
    title, toc, body = render_markdown(markdown)
    heatmaps = {
        metric: {"x": CONDITIONS, "y": CONDITIONS, "z": bundle["matrices"][metric].round(1).values.tolist()}
        for metric in METRICS
    }
    data_json = json.dumps({"heatmaps": heatmaps}, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root {{ --hyu-blue:{HYU_BLUE}; --hyu-sky:{HYU_SKY}; --hyu-red:{HYU_RED}; --ink:{INK}; --line:#d8e2f3; --soft:#f7fbff; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:Pretendard, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif; color:var(--ink); background:#fff; }}
.hero {{ background:linear-gradient(135deg,var(--hyu-blue),#0a4f93 58%,var(--hyu-sky)); color:#fff; padding:34px 42px; }}
.hero h1 {{ margin:0; font-size:34px; letter-spacing:-.04em; }}
.hero p {{ margin:10px 0 0; color:#e6f2ff; }}
.layout {{ display:grid; grid-template-columns:310px minmax(0,1fr); gap:26px; max-width:1520px; margin:0 auto; padding:28px; }}
nav {{ position:sticky; top:18px; align-self:start; max-height:calc(100vh - 36px); overflow:auto; border:1px solid var(--line); border-radius:22px; padding:20px; background:#fff; box-shadow:0 18px 45px rgba(0,52,120,.08); }}
nav strong {{ display:block; color:var(--hyu-blue); margin-bottom:12px; }}
nav a {{ display:block; color:#344054; text-decoration:none; padding:6px 0; line-height:1.35; }}
nav a:hover {{ color:var(--hyu-red); }}
.toc-level-2 {{ padding-left:10px; font-size:14px; }}
.toc-level-3 {{ padding-left:24px; font-size:13px; color:#667085; }}
main {{ min-width:0; border:1px solid var(--line); border-radius:26px; padding:42px 50px; background:#fff; box-shadow:0 22px 60px rgba(0,52,120,.08); }}
h1 {{ font-size:38px; line-height:1.16; letter-spacing:-.045em; margin-top:0; }}
h2 {{ margin-top:54px; padding-top:18px; border-top:2px solid var(--line); color:var(--hyu-blue); letter-spacing:-.03em; }}
h3 {{ margin-top:32px; color:#19395f; }}
h4 {{ color:#344054; margin-top:24px; }}
p, li {{ font-size:16px; line-height:1.76; }}
code {{ background:#eef4ff; color:#103767; padding:2px 6px; border-radius:7px; }}
.table-wrap {{ overflow-x:auto; border:1px solid var(--line); border-radius:16px; margin:18px 0 28px; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ padding:10px 12px; border-bottom:1px solid #e8eef8; text-align:left; vertical-align:top; white-space:pre-line; }}
th {{ background:var(--hyu-blue); color:#fff; font-weight:800; }}
tr:last-child td {{ border-bottom:none; }}
.heatmap-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-top:20px; }}
.heatmap-card {{ border:1px solid var(--line); border-radius:20px; background:var(--soft); padding:14px; min-height:450px; }}
@media (max-width:1000px) {{ .layout {{ display:block; padding:16px; }} nav {{ position:static; margin-bottom:18px; }} main {{ padding:26px 20px; }} .heatmap-grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header class="hero"><h1>{html.escape(title)}</h1><p>GraphRAG paper Section 4/5 and Appendix implementation on workspace_patent_v3</p></header>
<div class="layout"><nav><strong>목차</strong>{toc}<a class="toc-level-2" href="#interactive-heatmaps">Interactive Heatmaps</a></nav><main>{body}
<section id="interactive-heatmaps">
<h2>Interactive Heatmaps</h2>
<p>논문 Figure 2에 대응하는 v3 Experiment 1 win-rate heatmap이다.</p>
<div class="heatmap-grid" id="heatmapGrid"></div>
</section>
</main></div>
<script>
const DATA = {data_json};
const grid = document.getElementById("heatmapGrid");
const layoutBase = {{ paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"#fff", font:{{family:"Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif", color:"{INK}"}}, margin:{{l:80,r:30,t:42,b:70}} }};
for (const metric of Object.keys(DATA.heatmaps)) {{
  const card = document.createElement("div");
  card.className = "heatmap-card";
  grid.appendChild(card);
  const m = DATA.heatmaps[metric];
  Plotly.newPlot(card, [{{
    type:"heatmap",
    x:m.x,
    y:m.y,
    z:m.z,
    zmin:0,
    zmax:100,
    colorscale:[[0,"#fff5f5"],[0.5,"#dbeafe"],[1,"#003478"]],
    text:m.z.map(row => row.map(v => `${{Math.round(v)}}%`)),
    texttemplate:"%{{text}}",
    hovertemplate:"row=%{{y}}<br>col=%{{x}}<br>win=%{{z:.1f}}%<extra></extra>"
  }}], {{...layoutBase, title:metric, xaxis:{{side:"top"}}, yaxis:{{autorange:"reversed"}}}}, {{responsive:true}});
}}
</script>
</body>
</html>
"""


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = build_report_data()
    markdown = build_markdown(bundle)
    REPORT_MD.write_text(markdown, encoding="utf-8")
    REPORT_HTML.write_text(create_html(markdown, bundle), encoding="utf-8")
    print(f"wrote {REPORT_MD}")
    print(f"wrote {REPORT_HTML}")


if __name__ == "__main__":
    main()
