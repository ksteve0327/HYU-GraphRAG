#!/usr/bin/env python3
"""Run a 10-query answer smoke test over workspace_patent_v3 GraphRAG artifacts."""

from __future__ import annotations

import asyncio
import html
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import tiktoken
from openai import AsyncOpenAI


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
PILOT_PATH = ROOT / "experiments" / "paper_exp12_v3" / "run_pilot.py"

QUERIES_PATH = OUT_DIR / "example_queries.json"
ANSWERS_PATH = OUT_DIR / "answers.jsonl"
MAP_OUTPUTS_PATH = OUT_DIR / "map_outputs.jsonl"
CALL_LOG_PATH = OUT_DIR / "call_logs.jsonl"
STATUS_PATH = OUT_DIR / "progress_status.json"
ERRORS_PATH = OUT_DIR / "errors.jsonl"
SUMMARY_CSV_PATH = OUT_DIR / "query_smoke_summary.csv"
REPORT_MD_PATH = OUT_DIR / "query_smoke_test_report.md"
REPORT_HTML_PATH = OUT_DIR / "query_smoke_test_report.html"

CONDITION = "GR-L1"
HYU_BLUE = "#003478"
HYU_SKY = "#00A5E5"
HYU_RED = "#C8102E"
INK = "#182235"


EXAMPLE_QUERIES = [
    {
        "id": "TQ01",
        "question": "AI 시스템 반도체 특허 전체에서 가장 중심적인 기술 주제와 하위 기술 군집은 무엇인가?",
    },
    {
        "id": "TQ02",
        "question": "G06N-003/08, G06N-003/063 같은 IPC 분류는 신경망 가속, 메모리, 반도체 장치 기술과 어떻게 연결되는가?",
    },
    {
        "id": "TQ03",
        "question": "Samsung Electronics를 포함한 주요 출원인은 AI 반도체 특허에서 어떤 기술 포트폴리오 차이를 보이는가?",
    },
    {
        "id": "TQ04",
        "question": "뉴로모픽, 인메모리 컴퓨팅, systolic array, processing-in-memory 기술은 어떤 bridge technology 역할을 하는가?",
    },
    {
        "id": "TQ05",
        "question": "AI 반도체 특허에서 데이터 이동, 메모리 병목, direct memory access 문제는 어떤 해결 방향으로 제시되는가?",
    },
    {
        "id": "TQ06",
        "question": "AI accelerator 구조를 설명하는 핵심 component와 process entity는 무엇이며 서로 어떤 관계를 갖는가?",
    },
    {
        "id": "TQ07",
        "question": "온디바이스 AI, edge AI, 모바일 추론과 관련된 특허 기술은 어떤 응용 영역과 연결되는가?",
    },
    {
        "id": "TQ08",
        "question": "특허 분류와 기술어 기준으로 볼 때, AI 시스템 반도체 분야에서 경쟁이 집중된 기술 영역은 어디인가?",
    },
    {
        "id": "TQ09",
        "question": "특허 네트워크의 주요 기술 커뮤니티는 각각 어떤 전략적 의미를 가지며, 어떤 기술 축으로 구분되는가?",
    },
    {
        "id": "TQ10",
        "question": "현재 AI 시스템 반도체 특허 네트워크에서 향후 연구 또는 특허 공백으로 볼 수 있는 영역은 무엇인가?",
    },
]


def load_pilot_module() -> Any:
    spec = importlib.util.spec_from_file_location("paper_exp12_v3_runner", PILOT_PATH)
    if not spec or not spec.loader:
        raise RuntimeError(f"Cannot load {PILOT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def patch_pilot_paths(pilot: Any) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pilot.OUT_DIR = OUT_DIR
    pilot.QUESTIONS_PATH = QUERIES_PATH
    pilot.ANSWERS_PATH = ANSWERS_PATH
    pilot.MAP_OUTPUTS_PATH = MAP_OUTPUTS_PATH
    pilot.CALL_LOG_PATH = CALL_LOG_PATH
    pilot.STATUS_PATH = STATUS_PATH
    pilot.JUDGEMENTS_PATH = OUT_DIR / "judgements.jsonl"
    pilot.CLAIMS_PATH = OUT_DIR / "claims.jsonl"
    pilot.PAIRWISE_CSV_PATH = OUT_DIR / "pairwise_scores.csv"
    pilot.CLAIM_METRICS_CSV_PATH = OUT_DIR / "claim_metrics.csv"
    pilot.REPORT_MD_PATH = REPORT_MD_PATH
    pilot.REPORT_HTML_PATH = REPORT_HTML_PATH
    pilot.TARGET_FINAL_WORDS = "450-700 Korean words"
    pilot.BUDGET_ALERT_USD = 3.00


def write_queries() -> None:
    QUERIES_PATH.write_text(json.dumps(EXAMPLE_QUERIES, ensure_ascii=False, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def hangul_count(text: str) -> int:
    return len(re.findall(r"[가-힣]", text or ""))


def keyword_overlap(question: str, answer: str) -> int:
    tokens = re.findall(r"[A-Za-z0-9가-힣/-]{2,}", question.lower())
    stop = {"에서", "으로", "어떤", "무엇", "있는가", "관련", "기술", "특허", "기준", "현재"}
    terms = [t for t in tokens if t not in stop]
    answer_lower = answer.lower()
    return sum(1 for term in set(terms) if term in answer_lower)


def assess_answer(row: dict[str, Any]) -> dict[str, Any]:
    answer = str(row.get("answer", ""))
    question = str(row.get("question", ""))
    chars = len(answer)
    h_chars = hangul_count(answer)
    overlap = keyword_overlap(question, answer)
    bad_phrases = ["No relevant partial answers", "답변할 수 없습니다", "정보가 없습니다", "I cannot", "cannot answer"]
    has_bad_phrase = any(phrase.lower() in answer.lower() for phrase in bad_phrases)
    references = len(re.findall(r"\[Reports:\s*[^\]]+\]", answer))
    relevant_batches = int(row.get("relevant_batches", 0) or 0)
    passed = chars >= 450 and h_chars >= 180 and relevant_batches > 0 and not has_bad_phrase
    return {
        "id": row.get("question_id"),
        "condition": row.get("condition"),
        "chars": chars,
        "hangul_chars": h_chars,
        "keyword_overlap": overlap,
        "references": references,
        "map_batches": int(row.get("map_batches", 0) or 0),
        "relevant_batches": relevant_batches,
        "reduce_partials": int(row.get("reduce_partials", 0) or 0),
        "pass": passed,
        "reason": "pass" if passed else "length/context/refusal check failed",
    }


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(cell).replace("\n", "<br>").replace("|", "\\|") for cell in row) + " |")
    return "\n".join(out)


def short(text: str, limit: int = 360) -> str:
    value = re.sub(r"\s+", " ", text).strip()
    return value if len(value) <= limit else value[: limit - 1] + "…"


def render_report(summary: pd.DataFrame, answers: list[dict[str, Any]], status: dict[str, Any]) -> None:
    rows = [
        [
            row["id"],
            row["condition"],
            row["pass"],
            row["chars"],
            row["hangul_chars"],
            row["keyword_overlap"],
            row["references"],
            row["map_batches"],
            row["relevant_batches"],
            row["reduce_partials"],
        ]
        for _, row in summary.iterrows()
    ]
    query_rows = [[q["id"], q["question"]] for q in EXAMPLE_QUERIES]
    answer_blocks: list[str] = []
    for row in answers:
        assessment = summary[summary["id"] == row["question_id"]].iloc[0].to_dict()
        answer_blocks.extend(
            [
                f"### {row['question_id']}. {row['question']}",
                "",
                f"- 판정: `{assessment['pass']}` / 관련 map batch `{assessment['relevant_batches']}` / 글자 수 `{assessment['chars']}`",
                f"- 답변 요약: {short(row['answer'])}",
                "",
                "<details><summary>전체 답변 보기</summary>",
                "",
                row["answer"],
                "",
                "</details>",
                "",
            ]
        )

    markdown = "\n".join(
        [
            "# GraphRAG v3 예시 쿼리 10문항 답변 Smoke Test",
            "",
            f"- 테스트 조건: `{CONDITION}`",
            f"- 모델: `openai/gpt-4o-mini`",
            f"- 완료 답변: `{len(answers)}/10`",
            f"- 통과: `{int(summary['pass'].sum())}/10`",
            f"- API calls: `{status.get('calls', 0)}`",
            f"- input/output tokens: `{status.get('prompt_tokens', 0):,}` / `{status.get('completion_tokens', 0):,}`",
            f"- 추정 비용: `${float(status.get('estimated_cost_usd', 0.0)):.4f}`",
            "",
            "## 1. 예시 쿼리",
            "",
            md_table(["ID", "Query"], query_rows),
            "",
            "## 2. 자동 품질 점검 결과",
            "",
            "통과 기준은 `450자 이상`, `한글 180자 이상`, `관련 map batch 1개 이상`, `명시적 무응답/거절 문구 없음`이다. 이 검사는 답변 생성 정상성 확인용 smoke test이며, 정밀 평가는 judge 평가가 필요하다.",
            "",
            md_table(
                [
                    "ID",
                    "Condition",
                    "Pass",
                    "Chars",
                    "Hangul",
                    "Keyword overlap",
                    "References",
                    "Map batches",
                    "Relevant",
                    "Reduce partials",
                ],
                rows,
            ),
            "",
            "## 3. 답변 요약 및 원문",
            "",
            *answer_blocks,
        ]
    )
    REPORT_MD_PATH.write_text(markdown, encoding="utf-8")
    body = markdown_to_html(markdown)
    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GraphRAG v3 Query Smoke Test</title>
<style>
body {{ margin:0; font-family:Pretendard, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif; color:{INK}; background:#fff; }}
header {{ background:linear-gradient(135deg,{HYU_BLUE},#0a4f93 62%,{HYU_SKY}); color:#fff; padding:32px 44px; }}
main {{ max-width:1280px; margin:0 auto; padding:32px; }}
h1 {{ margin:0; letter-spacing:-.04em; }}
h2 {{ margin-top:44px; color:{HYU_BLUE}; border-top:2px solid #d8e2f3; padding-top:18px; }}
h3 {{ color:#19395f; }}
p, li {{ line-height:1.72; }}
code {{ background:#eef4ff; color:#103767; padding:2px 6px; border-radius:7px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; margin:18px 0 28px; }}
th, td {{ border:1px solid #e1e8f5; padding:9px 11px; vertical-align:top; }}
th {{ background:{HYU_BLUE}; color:#fff; }}
details {{ border:1px solid #d8e2f3; border-radius:14px; padding:12px 16px; background:#f7fbff; margin:12px 0 26px; }}
summary {{ cursor:pointer; color:{HYU_BLUE}; font-weight:800; }}
</style>
</head>
<body><header><h1>GraphRAG v3 Query Smoke Test</h1><p>예시 쿼리 10문항 답변 정상성 확인</p></header><main>{body}</main></body></html>"""
    REPORT_HTML_PATH.write_text(html_text, encoding="utf-8")


def markdown_to_html(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    in_table: list[str] = []
    in_list = False

    def inline(text: str) -> str:
        escaped = html.escape(text)
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)

    def flush_table() -> None:
        nonlocal in_table
        if not in_table:
            return
        headers = [c.strip() for c in in_table[0].strip("|").split("|")]
        rows = [[c.strip().replace("<br>", "\n") for c in row.strip("|").split("|")] for row in in_table[2:]]
        out.append("<table><thead><tr>")
        out.extend(f"<th>{inline(h)}</th>" for h in headers)
        out.append("</tr></thead><tbody>")
        for row in rows:
            out.append("<tr>")
            out.extend(f"<td>{inline(cell)}</td>" for cell in row)
            out.append("</tr>")
        out.append("</tbody></table>")
        in_table = []

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("|") and line.endswith("|"):
            close_list()
            in_table.append(line)
            continue
        flush_table()
        if not line.strip():
            close_list()
            continue
        if line.startswith("<details") or line.startswith("</details>") or line.startswith("<summary"):
            close_list()
            out.append(line)
            continue
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m:
            close_list()
            level = len(m.group(1))
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            continue
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        close_list()
        out.append(f"<p>{inline(line)}</p>")
    flush_table()
    close_list()
    return "\n".join(out)


async def main() -> None:
    pilot = load_pilot_module()
    patch_pilot_paths(pilot)
    write_queries()

    api_key = pilot.load_env()
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=pilot.REQUEST_TIMEOUT_SEC)
    tokenizer = tiktoken.get_encoding("o200k_base")
    ledger = pilot.Ledger()
    ledger.set_phase("load_data", "Reading GraphRAG artifacts")
    data = pilot.load_data()
    condition_batches = pilot.build_condition_batches(data, tokenizer)
    ledger.total_planned_calls = len(EXAMPLE_QUERIES) * (len(condition_batches[CONDITION]) + 1)
    ledger.write_status()
    print(f"[PLAN] {CONDITION} batches={len(condition_batches[CONDITION])}, planned_calls≈{ledger.total_planned_calls}", flush=True)

    semaphore = asyncio.Semaphore(4)
    for query in EXAMPLE_QUERIES:
        await pilot.run_map_reduce_condition(
            client,
            ledger,
            tokenizer,
            question=query,
            condition=CONDITION,
            batches=condition_batches[CONDITION],
            context_name=pilot.REPORT_CONTEXT_NAME,
            semaphore=semaphore,
        )

    answers = read_jsonl(ANSWERS_PATH)
    summary_rows = [assess_answer(row) for row in answers if row.get("condition") == CONDITION]
    summary = pd.DataFrame(summary_rows).sort_values("id")
    summary.to_csv(SUMMARY_CSV_PATH, index=False, encoding="utf-8-sig")
    status = json.loads(STATUS_PATH.read_text(encoding="utf-8")) if STATUS_PATH.exists() else {}
    render_report(summary, sorted(answers, key=lambda r: r["question_id"]), status)
    ledger.set_phase("complete", f"Report written: {REPORT_HTML_PATH}")
    print(f"[DONE] {REPORT_MD_PATH}", flush=True)
    print(f"[DONE] {REPORT_HTML_PATH}", flush=True)
    print(f"[DONE] {SUMMARY_CSV_PATH}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
