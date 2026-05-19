#!/usr/bin/env python3
"""Run a 5-question GraphRAG paper-style pilot experiment on workspace_patent_v3.

This runner intentionally does not import the local ``graphrag`` package because
the workspace CLI environment may be broken. It reuses the generated parquet
artifacts and implements the paper-style global map-reduce, SS baseline,
metric-batch judge, and claim analysis directly.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import lancedb
import pandas as pd
import tiktoken
from openai import AsyncOpenAI


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
LANCEDB_DIR = OUTPUT_DIR / "lancedb"

QUESTION_MODEL = "openai/gpt-4o"
ANSWER_MODEL = "openai/gpt-4o-mini"
JUDGE_MODEL = "openai/gpt-4o-mini"
CLAIM_MODEL = "openai/gpt-4o-mini"
EMBEDDING_MODEL = "openai/text-embedding-3-small"

PRICE_PER_MILLION = {
    "openai/gpt-4o": {"input": 2.50, "output": 10.00},
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
    # Used only for SS query embeddings. This is a tiny cost relative to the
    # chat calls; included so the cost ledger is conservative.
    "openai/text-embedding-3-small": {"input": 0.02, "output": 0.00},
}

CONDITIONS = ["GR-L0", "GR-L1", "GR-L2", "GR-L3", "GR-L4", "GR-L5", "SS", "TS-full"]
GRAPH_LEVELS = {"GR-L0": 0, "GR-L1": 1, "GR-L2": 2, "GR-L3": 3, "GR-L4": 4, "GR-L5": 5}
METRICS = {
    "comprehensiveness": (
        "How much detail does the answer provide to cover all aspects and "
        "details of the question? A comprehensive answer should be thorough "
        "and complete, without being redundant or irrelevant."
    ),
    "diversity": (
        "How varied and rich is the answer in providing different perspectives "
        "and insights on the question? A diverse answer should be multi-faceted "
        "and should include different evidence or angles."
    ),
    "empowerment": (
        "How well does the answer help the reader understand and make informed "
        "judgements about the topic without being misled or making fallacious "
        "assumptions?"
    ),
    "directness": (
        "How specifically and clearly does the answer address the question? A "
        "direct answer should provide a clear and concise answer to the question "
        "without unnecessary information."
    ),
}
THRESHOLDS = [0.5, 0.6, 0.7, 0.8]

MAX_CONTEXT_TOKENS = 12_000
TARGET_FINAL_WORDS = "600-900 Korean words"
REPORT_CONTEXT_NAME = "Reports"
SOURCE_CONTEXT_NAME = "Sources"
MAX_RETRIES = 3
REQUEST_TIMEOUT_SEC = 180
BUDGET_ALERT_USD = 15.00


QUESTIONS_PATH = OUT_DIR / "questions.json"
ANSWERS_PATH = OUT_DIR / "answers.jsonl"
MAP_OUTPUTS_PATH = OUT_DIR / "map_outputs.jsonl"
JUDGEMENTS_PATH = OUT_DIR / "judgements.jsonl"
CLAIMS_PATH = OUT_DIR / "claims.jsonl"
CALL_LOG_PATH = OUT_DIR / "call_logs.jsonl"
STATUS_PATH = OUT_DIR / "progress_status.json"
PAIRWISE_CSV_PATH = OUT_DIR / "pairwise_scores.csv"
CLAIM_METRICS_CSV_PATH = OUT_DIR / "claim_metrics.csv"
REPORT_MD_PATH = OUT_DIR / "graphrag_paper_exp12_v3_report.md"
REPORT_HTML_PATH = OUT_DIR / "graphrag_paper_exp12_v3_report.html"


@dataclass
class CallUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    usage_source: str = "api"


class Ledger:
    def __init__(self) -> None:
        self.started_at = time.time()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0
        self.retries = 0
        self.json_failures = 0
        self.budget_alerted = False
        self.phase = "init"
        self.detail = ""
        self.total_planned_calls = 0
        self.completed_units = 0
        self.total_units = 0
        if CALL_LOG_PATH.exists():
            for row in read_jsonl(CALL_LOG_PATH):
                self.calls += 1
                self.prompt_tokens += int(row.get("prompt_tokens", 0) or 0)
                self.completion_tokens += int(row.get("completion_tokens", 0) or 0)
                self.cost_usd += float(row.get("estimated_cost_usd", 0.0) or 0.0)
                self.retries += int(row.get("retry_count", 0) or 0)
                if row.get("json_valid") is False:
                    self.json_failures += 1
                if row.get("budget_alerted"):
                    self.budget_alerted = True

    def add(
        self,
        *,
        phase: str,
        question_id: str | None,
        condition: str | None,
        model: str,
        usage: CallUsage,
        elapsed_sec: float,
        retry_count: int,
        json_valid: bool | None,
        cache_key: str,
    ) -> None:
        self.calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.cost_usd += usage.cost_usd
        self.retries += retry_count
        if json_valid is False:
            self.json_failures += 1
        alerted_now = False
        if self.cost_usd >= BUDGET_ALERT_USD and not self.budget_alerted:
            self.budget_alerted = True
            alerted_now = True
            print(
                f"\n[BUDGET ALERT] Estimated spend reached ${self.cost_usd:.2f} "
                f"(threshold ${BUDGET_ALERT_USD:.2f}). Continuing as requested.\n",
                flush=True,
            )
        append_jsonl(
            CALL_LOG_PATH,
            {
                "timestamp": utc_now(),
                "phase": phase,
                "question_id": question_id,
                "condition": condition,
                "model": model,
                "elapsed_sec": round(elapsed_sec, 3),
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "estimated_cost_usd": round(usage.cost_usd, 6),
                "cumulative_cost_usd": round(self.cost_usd, 6),
                "retry_count": retry_count,
                "json_valid": json_valid,
                "usage_source": usage.usage_source,
                "cache_key": cache_key,
                "budget_alerted": alerted_now,
            },
        )
        self.write_status()

    def write_status(self) -> None:
        elapsed = time.time() - self.started_at
        avg_call_sec = elapsed / max(self.calls, 1)
        remaining_calls = max(self.total_planned_calls - self.calls, 0)
        estimated_remaining_sec = avg_call_sec * remaining_calls
        status = {
            "timestamp": utc_now(),
            "phase": self.phase,
            "detail": self.detail,
            "elapsed_sec": round(elapsed, 1),
            "calls": self.calls,
            "total_planned_calls": self.total_planned_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "estimated_cost_usd": round(self.cost_usd, 4),
            "budget_alert_threshold_usd": BUDGET_ALERT_USD,
            "budget_alerted": self.budget_alerted,
            "retries": self.retries,
            "json_failures": self.json_failures,
            "json_failure_rate": round(self.json_failures / max(self.calls, 1), 4),
            "estimated_remaining_sec": round(estimated_remaining_sec, 1),
        }
        STATUS_PATH.write_text(json.dumps(status, ensure_ascii=False, indent=2))

    def set_phase(self, phase: str, detail: str = "") -> None:
        self.phase = phase
        self.detail = detail
        self.write_status()
        print_status(status_prefix=f"[PHASE] {phase}", detail=detail, ledger=self)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "visualizations").mkdir(exist_ok=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cache_map(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    out = {}
    for row in read_jsonl(path):
        out[tuple(row.get(k) for k in key_fields)] = row
    return out


def load_env() -> str:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("GRAPHRAG_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY or GRAPHRAG_API_KEY in environment/.env")
    return api_key


def model_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price = PRICE_PER_MILLION.get(model, {"input": 0.0, "output": 0.0})
    return (prompt_tokens / 1_000_000) * price["input"] + (
        completion_tokens / 1_000_000
    ) * price["output"]


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_json(text: str) -> Any:
    cleaned = strip_json_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start_obj = cleaned.find("{")
        start_arr = cleaned.find("[")
        starts = [i for i in [start_obj, start_arr] if i >= 0]
        if not starts:
            raise
        start = min(starts)
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        if end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def token_len(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text or ""))


def batch_rows(
    rows: list[tuple[str, str]],
    *,
    tokenizer: Any,
    max_tokens: int,
    context_name: str,
) -> list[str]:
    batches: list[str] = []
    header = f"---{context_name}---\nid|content\n"
    current = header
    current_tokens = token_len(tokenizer, current)
    for row_id, content in rows:
        line = f"{row_id}|{str(content).replace(chr(10), ' ')[:20000]}\n"
        line_tokens = token_len(tokenizer, line)
        if current_tokens + line_tokens > max_tokens and current != header:
            batches.append(current)
            current = header
            current_tokens = token_len(tokenizer, current)
        if line_tokens > max_tokens:
            # Split pathological rows rather than dropping them.
            pieces = split_text_by_tokens(str(content), tokenizer, max_tokens - token_len(tokenizer, header) - 100)
            for idx, piece in enumerate(pieces):
                piece_line = f"{row_id}.{idx}|{piece.replace(chr(10), ' ')}\n"
                if current != header:
                    batches.append(current)
                current = header + piece_line
                current_tokens = token_len(tokenizer, current)
            continue
        current += line
        current_tokens += line_tokens
    if current != header:
        batches.append(current)
    return batches


def split_text_by_tokens(text: str, tokenizer: Any, max_tokens: int) -> list[str]:
    tokens = tokenizer.encode(text or "")
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunks.append(tokenizer.decode(tokens[i : i + max_tokens]))
    return chunks


def print_status(status_prefix: str, detail: str, ledger: Ledger) -> None:
    elapsed_min = (time.time() - ledger.started_at) / 60
    remaining_min = json.loads(STATUS_PATH.read_text()).get("estimated_remaining_sec", 0) / 60 if STATUS_PATH.exists() else 0
    print(
        f"{status_prefix} {detail} | elapsed={elapsed_min:.1f}m "
        f"calls={ledger.calls}/{ledger.total_planned_calls} "
        f"tokens(in/out)={ledger.prompt_tokens}/{ledger.completion_tokens} "
        f"cost=${ledger.cost_usd:.2f} eta={remaining_min:.1f}m",
        flush=True,
    )


async def call_chat(
    client: AsyncOpenAI,
    ledger: Ledger,
    *,
    phase: str,
    question_id: str | None,
    condition: str | None,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    expect_json: bool = False,
    cache_key: str,
    tokenizer: Any,
) -> tuple[str, Any | None]:
    retry_count = 0
    last_text = ""
    while retry_count < MAX_RETRIES:
        started = time.time()
        json_valid: bool | None = None
        try:
            kwargs: dict[str, Any] = {}
            if expect_json:
                kwargs["response_format"] = {"type": "json_object"}
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                ),
                timeout=REQUEST_TIMEOUT_SEC,
            )
            elapsed = time.time() - started
            text = response.choices[0].message.content or ""
            last_text = text
            usage_obj = getattr(response, "usage", None)
            if usage_obj:
                prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
                usage_source = "api"
            else:
                prompt_tokens = sum(token_len(tokenizer, m.get("content", "")) for m in messages)
                completion_tokens = token_len(tokenizer, text)
                usage_source = "estimated"
            usage = CallUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=model_cost(model, prompt_tokens, completion_tokens),
                usage_source=usage_source,
            )
            parsed = None
            if expect_json:
                try:
                    parsed = parse_json(text)
                    json_valid = True
                except Exception:
                    json_valid = False
                    ledger.add(
                        phase=phase,
                        question_id=question_id,
                        condition=condition,
                        model=model,
                        usage=usage,
                        elapsed_sec=elapsed,
                        retry_count=retry_count,
                        json_valid=json_valid,
                        cache_key=cache_key,
                    )
                    retry_count += 1
                    await asyncio.sleep(2 * retry_count)
                    continue
            ledger.add(
                phase=phase,
                question_id=question_id,
                condition=condition,
                model=model,
                usage=usage,
                elapsed_sec=elapsed,
                retry_count=retry_count,
                json_valid=json_valid,
                cache_key=cache_key,
            )
            return text, parsed
        except Exception as error:  # noqa: BLE001
            elapsed = time.time() - started
            retry_count += 1
            append_jsonl(
                OUT_DIR / "errors.jsonl",
                {
                    "timestamp": utc_now(),
                    "phase": phase,
                    "question_id": question_id,
                    "condition": condition,
                    "model": model,
                    "retry_count": retry_count,
                    "elapsed_sec": round(elapsed, 3),
                    "error": repr(error),
                    "last_text_prefix": last_text[:500],
                },
            )
            print(f"[ERROR] {phase} {question_id} {condition}: {error!r}; retry={retry_count}", flush=True)
            await asyncio.sleep(3 * retry_count)
    raise RuntimeError(f"LLM call failed after retries: {phase} {question_id} {condition}")


async def call_embedding(
    client: AsyncOpenAI,
    ledger: Ledger,
    *,
    question_id: str,
    text: str,
    tokenizer: Any,
) -> list[float]:
    started = time.time()
    response = await asyncio.wait_for(
        client.embeddings.create(model=EMBEDDING_MODEL, input=text),
        timeout=REQUEST_TIMEOUT_SEC,
    )
    elapsed = time.time() - started
    usage_obj = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0) if usage_obj else token_len(tokenizer, text)
    usage = CallUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        cost_usd=model_cost(EMBEDDING_MODEL, prompt_tokens, 0),
        usage_source="api" if usage_obj else "estimated",
    )
    ledger.add(
        phase="embedding",
        question_id=question_id,
        condition="SS",
        model=EMBEDDING_MODEL,
        usage=usage,
        elapsed_sec=elapsed,
        retry_count=0,
        json_valid=None,
        cache_key=stable_hash(question_id + text),
    )
    return list(response.data[0].embedding)


def load_data() -> dict[str, pd.DataFrame]:
    return {
        "reports": pd.read_parquet(OUTPUT_DIR / "community_reports.parquet"),
        "communities": pd.read_parquet(OUTPUT_DIR / "communities.parquet"),
        "text_units": pd.read_parquet(OUTPUT_DIR / "text_units.parquet"),
        "entities": pd.read_parquet(OUTPUT_DIR / "entities.parquet"),
        "relationships": pd.read_parquet(OUTPUT_DIR / "relationships.parquet"),
    }


def select_reports_for_level(reports: pd.DataFrame, communities: pd.DataFrame, level: int) -> pd.DataFrame:
    nodes = communities.explode("entity_ids")
    nodes = nodes[nodes.level <= level].copy()
    reps = reports[reports.level <= level].copy()
    nodes["community"] = nodes["community"].fillna(-1).astype(int)
    filtered = (
        nodes.groupby(["title"]).agg({"community": "max"}).reset_index()["community"].drop_duplicates()
    )
    selected = reps.merge(filtered, on="community", how="inner")
    return selected.sort_values(["rank", "community"], ascending=[False, True])


async def ensure_questions(
    client: AsyncOpenAI,
    ledger: Ledger,
    tokenizer: Any,
) -> list[dict[str, str]]:
    if QUESTIONS_PATH.exists():
        return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    ledger.set_phase("question_generation", "Generating 5 global sensemaking questions")
    prompt = """
You are designing a small pilot benchmark for a GraphRAG experiment.
Corpus: 6,645 AI system semiconductor patent documents. The data includes patent titles,
abstract-like technical text, applicants/assignees, technology categories, subcategories,
IPC information, and GraphRAG-extracted entities/relationships/communities.

Generate exactly 5 Korean global sensemaking questions. The questions must require
understanding the whole corpus, not retrieval of one patent. Focus on:
1. technology landscape,
2. semantic technology communities,
3. applicant strategy,
4. cross-category/IPC convergence,
5. bridge technologies or gaps.

Return JSON only:
{"questions":[{"id":"Q1","question":"..."}, ...]}
"""
    _, parsed = await call_chat(
        client,
        ledger,
        phase="question_generation",
        question_id=None,
        condition=None,
        model=QUESTION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1400,
        temperature=0.2,
        expect_json=True,
        cache_key="questions_v1",
        tokenizer=tokenizer,
    )
    questions = parsed.get("questions", []) if isinstance(parsed, dict) else []
    if len(questions) != 5:
        raise RuntimeError(f"Expected 5 questions, got {len(questions)}")
    QUESTIONS_PATH.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    return questions


def map_prompt(question: str, context: str, context_name: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are an analyst answering a global sensemaking question over an AI system "
                "semiconductor patent corpus. Use only the provided context. If the context is "
                "not relevant, return score 0 and an empty answer. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": f"""
Question:
{question}

Context type: {context_name}
{context}

Return JSON:
{{
  "score": <integer 0-100, helpfulness for answering the question>,
  "answer": "<Korean partial answer grounded in the provided context. Include relevant ids in brackets like [{context_name}: id]. Keep under 250 words.>"
}}
""",
        },
    ]


def reduce_prompt(question: str, partials: list[dict[str, Any]], context_name: str) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[score={p.get('score', 0)} source={p.get('batch_id')}]\n{p.get('answer', '')}"
        for p in partials
        if int(p.get("score", 0) or 0) > 0 and p.get("answer")
    )
    if not context:
        context = "No relevant partial answers were found."
    return [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant synthesizing partial analyst reports into a final "
                "global answer. Do not invent facts. Preserve data references when available."
            ),
        },
        {
            "role": "user",
            "content": f"""
Question:
{question}

Partial answers ranked by helpfulness:
{context}

Write the final answer in Korean. Target length: {TARGET_FINAL_WORDS}.
Use clear section headings. Explain the main evidence, trade-offs, and limitations.
Use references like [{context_name}: id] when present.
""",
        },
    ]


async def run_map_reduce_condition(
    client: AsyncOpenAI,
    ledger: Ledger,
    tokenizer: Any,
    *,
    question: dict[str, str],
    condition: str,
    batches: list[str],
    context_name: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    qid = question["id"]
    existing_answers = cache_map(ANSWERS_PATH, ("question_id", "condition"))
    if (qid, condition) in existing_answers:
        return existing_answers[(qid, condition)]

    existing_maps = cache_map(MAP_OUTPUTS_PATH, ("question_id", "condition", "batch_id"))

    async def run_one(batch_id: int, batch_context: str) -> dict[str, Any]:
        key = (qid, condition, str(batch_id))
        if key in existing_maps:
            return existing_maps[key]
        async with semaphore:
            _, parsed = await call_chat(
                client,
                ledger,
                phase="map",
                question_id=qid,
                condition=condition,
                model=ANSWER_MODEL,
                messages=map_prompt(question["question"], batch_context, context_name),
                max_tokens=650,
                temperature=0.0,
                expect_json=True,
                cache_key=stable_hash(f"map:{qid}:{condition}:{batch_id}"),
                tokenizer=tokenizer,
            )
        row = {
            "timestamp": utc_now(),
            "question_id": qid,
            "condition": condition,
            "batch_id": str(batch_id),
            "score": int(parsed.get("score", 0) or 0),
            "answer": str(parsed.get("answer", "")),
        }
        append_jsonl(MAP_OUTPUTS_PATH, row)
        return row

    ledger.set_phase("answer_map", f"{qid} {condition}: {len(batches)} map batches")
    map_rows = await asyncio.gather(
        *(run_one(i, batch) for i, batch in enumerate(batches, start=1))
    )
    relevant = sorted(
        [r for r in map_rows if int(r.get("score", 0) or 0) > 0 and r.get("answer")],
        key=lambda r: int(r.get("score", 0) or 0),
        reverse=True,
    )
    reduce_context: list[dict[str, Any]] = []
    used_tokens = 0
    for row in relevant:
        row_tokens = token_len(tokenizer, row.get("answer", ""))
        if used_tokens + row_tokens > MAX_CONTEXT_TOKENS:
            break
        reduce_context.append(row)
        used_tokens += row_tokens

    ledger.set_phase("answer_reduce", f"{qid} {condition}: reducing {len(reduce_context)} partials")
    text, _ = await call_chat(
        client,
        ledger,
        phase="reduce",
        question_id=qid,
        condition=condition,
        model=ANSWER_MODEL,
        messages=reduce_prompt(question["question"], reduce_context, context_name),
        max_tokens=1600,
        temperature=0.0,
        expect_json=False,
        cache_key=stable_hash(f"reduce:{qid}:{condition}"),
        tokenizer=tokenizer,
    )
    answer_row = {
        "timestamp": utc_now(),
        "question_id": qid,
        "question": question["question"],
        "condition": condition,
        "answer": text,
        "map_batches": len(batches),
        "relevant_batches": len(relevant),
        "reduce_partials": len(reduce_context),
    }
    append_jsonl(ANSWERS_PATH, answer_row)
    return answer_row


async def run_ss_condition(
    client: AsyncOpenAI,
    ledger: Ledger,
    tokenizer: Any,
    *,
    question: dict[str, str],
    text_units: pd.DataFrame,
) -> dict[str, Any]:
    qid = question["id"]
    condition = "SS"
    existing_answers = cache_map(ANSWERS_PATH, ("question_id", "condition"))
    if (qid, condition) in existing_answers:
        return existing_answers[(qid, condition)]

    ledger.set_phase("answer_ss", f"{qid} SS vector retrieval")
    try:
        vector = await call_embedding(client, ledger, question_id=qid, text=question["question"], tokenizer=tokenizer)
        db = lancedb.connect(str(LANCEDB_DIR))
        table = db.open_table("text_unit_text")
        results = table.search(vector).limit(25).to_pandas()
        selected_ids = set(results["id"].astype(str).tolist())
        selected = text_units[text_units["id"].astype(str).isin(selected_ids)].copy()
    except Exception as error:  # noqa: BLE001
        append_jsonl(
            OUT_DIR / "errors.jsonl",
            {
                "timestamp": utc_now(),
                "phase": "ss_embedding_search",
                "question_id": qid,
                "error": repr(error),
            },
        )
        selected = lexical_retrieval(question["question"], text_units, top_k=25)

    rows = [(str(r.human_readable_id), r.text) for r in selected.itertuples(index=False)]
    batches = batch_rows(rows, tokenizer=tokenizer, max_tokens=MAX_CONTEXT_TOKENS, context_name=SOURCE_CONTEXT_NAME)
    context = batches[0] if batches else "No sources found."
    text, _ = await call_chat(
        client,
        ledger,
        phase="ss_answer",
        question_id=qid,
        condition=condition,
        model=ANSWER_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer the question using only the retrieved source chunks. Write in Korean.",
            },
            {
                "role": "user",
                "content": f"Question:\n{question['question']}\n\nRetrieved sources:\n{context}\n\nTarget length: {TARGET_FINAL_WORDS}. Include source ids when useful.",
            },
        ],
        max_tokens=1600,
        temperature=0.0,
        expect_json=False,
        cache_key=stable_hash(f"ss:{qid}"),
        tokenizer=tokenizer,
    )
    row = {
        "timestamp": utc_now(),
        "question_id": qid,
        "question": question["question"],
        "condition": condition,
        "answer": text,
        "retrieved_units": len(selected),
        "map_batches": 0,
        "relevant_batches": 0,
        "reduce_partials": 0,
    }
    append_jsonl(ANSWERS_PATH, row)
    return row


def lexical_retrieval(query: str, text_units: pd.DataFrame, top_k: int) -> pd.DataFrame:
    terms = [t for t in re.split(r"\W+", query.lower()) if len(t) >= 2]
    if not terms:
        return text_units.head(top_k)
    scored = []
    for idx, text in enumerate(text_units["text"].fillna("")):
        lower = str(text).lower()
        score = sum(lower.count(term) for term in terms)
        if score:
            scored.append((score, idx))
    if not scored:
        return text_units.head(top_k)
    top_idx = [idx for _, idx in sorted(scored, reverse=True)[:top_k]]
    return text_units.iloc[top_idx]


def build_condition_batches(data: dict[str, pd.DataFrame], tokenizer: Any) -> dict[str, list[str]]:
    batches: dict[str, list[str]] = {}
    for condition, level in GRAPH_LEVELS.items():
        selected = select_reports_for_level(data["reports"], data["communities"], level)
        rows = [(str(r.community), r.summary) for r in selected.itertuples(index=False)]
        random.Random(86 + level).shuffle(rows)
        batches[condition] = batch_rows(
            rows,
            tokenizer=tokenizer,
            max_tokens=MAX_CONTEXT_TOKENS,
            context_name=REPORT_CONTEXT_NAME,
        )
    rows = [(str(r.human_readable_id), r.text) for r in data["text_units"].itertuples(index=False)]
    batches["TS-full"] = batch_rows(
        rows,
        tokenizer=tokenizer,
        max_tokens=MAX_CONTEXT_TOKENS,
        context_name=SOURCE_CONTEXT_NAME,
    )
    return batches


async def run_answers(
    client: AsyncOpenAI,
    ledger: Ledger,
    tokenizer: Any,
    questions: list[dict[str, str]],
    data: dict[str, pd.DataFrame],
    condition_batches: dict[str, list[str]],
    concurrency: int,
) -> None:
    semaphore = asyncio.Semaphore(concurrency)
    for question in questions:
        for condition in ["GR-L0", "GR-L1", "GR-L2", "GR-L3", "GR-L4", "GR-L5"]:
            await run_map_reduce_condition(
                client,
                ledger,
                tokenizer,
                question=question,
                condition=condition,
                batches=condition_batches[condition],
                context_name=REPORT_CONTEXT_NAME,
                semaphore=semaphore,
            )
        await run_ss_condition(client, ledger, tokenizer, question=question, text_units=data["text_units"])
        await run_map_reduce_condition(
            client,
            ledger,
            tokenizer,
            question=question,
            condition="TS-full",
            batches=condition_batches["TS-full"],
            context_name=SOURCE_CONTEXT_NAME,
            semaphore=semaphore,
        )


def get_answers_by_question() -> dict[str, dict[str, dict[str, Any]]]:
    answers: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in read_jsonl(ANSWERS_PATH):
        answers[row["question_id"]][row["condition"]] = row
    return answers


def judge_prompt(question: str, metric_name: str, metric: str, answers: dict[str, str]) -> list[dict[str, str]]:
    answer_block = "\n\n".join(f"## {cond}\n{answers[cond]}" for cond in CONDITIONS)
    pairs = [{"a": a, "b": b} for a, b in combinations(CONDITIONS, 2)]
    return [
        {
            "role": "system",
            "content": (
                "You are a strict evaluator for a GraphRAG paper-style experiment. "
                "Compare answers pairwise according to exactly one metric. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": f"""
Question:
{question}

Metric name: {metric_name}
Metric definition: {metric}

Answers:
{answer_block}

Compare these condition pairs:
{json.dumps(pairs, ensure_ascii=False)}

Return JSON with exactly this structure:
{{
  "metric": "{metric_name}",
  "comparisons": [
    {{"a":"GR-L0","b":"GR-L1","winner":"a|b|tie","reasoning":"short reason"}}
  ]
}}
Rules:
- Include all 28 pairs.
- winner must be "a", "b", or "tie".
- Do not add markdown fences.
""",
        },
    ]


async def run_judgements(
    client: AsyncOpenAI,
    ledger: Ledger,
    tokenizer: Any,
    questions: list[dict[str, str]],
    repeats: int,
) -> None:
    existing = cache_map(JUDGEMENTS_PATH, ("question_id", "metric", "repeat"))
    answers_by_q = get_answers_by_question()
    for question in questions:
        qid = question["id"]
        if any(c not in answers_by_q.get(qid, {}) for c in CONDITIONS):
            missing = [c for c in CONDITIONS if c not in answers_by_q.get(qid, {})]
            raise RuntimeError(f"Missing answers for {qid}: {missing}")
        answer_texts = {c: answers_by_q[qid][c]["answer"] for c in CONDITIONS}
        for repeat in range(1, repeats + 1):
            for metric_name, metric in METRICS.items():
                if (qid, metric_name, repeat) in existing:
                    continue
                ledger.set_phase("judge", f"{qid} {metric_name} repeat {repeat}")
                _, parsed = await call_chat(
                    client,
                    ledger,
                    phase="judge",
                    question_id=qid,
                    condition=f"{metric_name}:r{repeat}",
                    model=JUDGE_MODEL,
                    messages=judge_prompt(question["question"], metric_name, metric, answer_texts),
                    max_tokens=5000,
                    temperature=0.0,
                    expect_json=True,
                    cache_key=stable_hash(f"judge:{qid}:{metric_name}:{repeat}"),
                    tokenizer=tokenizer,
                )
                comparisons = parsed.get("comparisons", []) if isinstance(parsed, dict) else []
                expected_pairs = len(list(combinations(CONDITIONS, 2)))
                if len(comparisons) != expected_pairs:
                    raise RuntimeError(f"Judge returned {len(comparisons)} comparisons for {qid} {metric_name} r{repeat}; expected {expected_pairs}")
                append_jsonl(
                    JUDGEMENTS_PATH,
                    {
                        "timestamp": utc_now(),
                        "question_id": qid,
                        "question": question["question"],
                        "metric": metric_name,
                        "repeat": repeat,
                        "comparisons": comparisons,
                    },
                )


def claim_prompt(question: str, condition: str, answer: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Extract factual claims from an answer. A factual claim explicitly presents "
                "a verifiable fact. Decompose compound sentences into simple, self-contained claims. "
                "Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": f"""
Question:
{question}

Condition:
{condition}

Answer:
{answer}

Return JSON:
{{"claims":["claim 1", "claim 2"]}}
""",
        },
    ]


async def run_claims(
    client: AsyncOpenAI,
    ledger: Ledger,
    tokenizer: Any,
) -> None:
    existing = cache_map(CLAIMS_PATH, ("question_id", "condition"))
    for answer in read_jsonl(ANSWERS_PATH):
        qid = answer["question_id"]
        condition = answer["condition"]
        if (qid, condition) in existing:
            continue
        ledger.set_phase("claim_extraction", f"{qid} {condition}")
        _, parsed = await call_chat(
            client,
            ledger,
            phase="claim_extraction",
            question_id=qid,
            condition=condition,
            model=CLAIM_MODEL,
            messages=claim_prompt(answer["question"], condition, answer["answer"]),
            max_tokens=2400,
            temperature=0.0,
            expect_json=True,
            cache_key=stable_hash(f"claims:{qid}:{condition}"),
            tokenizer=tokenizer,
        )
        raw_claims = parsed.get("claims", []) if isinstance(parsed, dict) else []
        claims = []
        seen = set()
        for claim in raw_claims:
            claim = str(claim).strip()
            key = re.sub(r"\s+", " ", claim.lower())
            if claim and key not in seen:
                claims.append(claim)
                seen.add(key)
        append_jsonl(
            CLAIMS_PATH,
            {
                "timestamp": utc_now(),
                "question_id": qid,
                "question": answer["question"],
                "condition": condition,
                "claims": claims,
                "claim_count": len(claims),
            },
        )


def normalize_tokens(text: str) -> list[str]:
    words = [w for w in re.split(r"\s+", re.sub(r"[^\w가-힣]+", " ", text.lower()).strip()) if w]
    if len(words) >= 2:
        return words
    return list(text.lower())


def lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b, start=1):
            curr.append(prev[j - 1] + 1 if x == y else max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l_distance(a: str, b: str) -> float:
    ta, tb = normalize_tokens(a), normalize_tokens(b)
    if not ta or not tb:
        return 1.0
    lcs = lcs_len(ta, tb)
    score = (2 * lcs) / (len(ta) + len(tb))
    return 1.0 - score


def complete_link_distance(cluster_a: list[int], cluster_b: list[int], distances: dict[tuple[int, int], float]) -> float:
    max_dist = 0.0
    for i in cluster_a:
        for j in cluster_b:
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            max_dist = max(max_dist, distances[key])
    return max_dist


def cluster_count(claims: list[str], threshold: float) -> int:
    n = len(claims)
    if n <= 1:
        return n
    distances = {
        (i, j): rouge_l_distance(claims[i], claims[j])
        for i in range(n)
        for j in range(i + 1, n)
    }
    clusters = [[i] for i in range(n)]
    while True:
        best_pair = None
        best_dist = 999.0
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = complete_link_distance(clusters[i], clusters[j], distances)
                if dist <= threshold and dist < best_dist:
                    best_dist = dist
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
    return len(clusters)


def compute_results() -> None:
    judge_rows = read_jsonl(JUDGEMENTS_PATH)
    pairwise_records = []
    scores: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in judge_rows:
        metric = row["metric"]
        qid = row["question_id"]
        repeat = row["repeat"]
        for comp in row["comparisons"]:
            a = comp["a"]
            b = comp["b"]
            winner = comp["winner"]
            if winner == "a":
                a_score, b_score = 100, 0
            elif winner == "b":
                a_score, b_score = 0, 100
            else:
                a_score, b_score = 50, 50
            pairwise_records.append(
                {
                    "question_id": qid,
                    "metric": metric,
                    "repeat": repeat,
                    "condition_a": a,
                    "condition_b": b,
                    "winner": winner,
                    "score_a": a_score,
                    "score_b": b_score,
                    "reasoning": comp.get("reasoning", ""),
                }
            )
            scores[(metric, a, b)].append(a_score)
            scores[(metric, b, a)].append(b_score)
    pd.DataFrame(pairwise_records).to_csv(PAIRWISE_CSV_PATH, index=False)

    claim_records = []
    for row in read_jsonl(CLAIMS_PATH):
        base = {
            "question_id": row["question_id"],
            "condition": row["condition"],
            "claim_count": row["claim_count"],
        }
        for threshold in THRESHOLDS:
            base[f"clusters_t{threshold}"] = cluster_count(row["claims"], threshold)
        claim_records.append(base)
    pd.DataFrame(claim_records).to_csv(CLAIM_METRICS_CSV_PATH, index=False)


def heatmap_html(metric: str, df: pd.DataFrame) -> str:
    rows = []
    for a in CONDITIONS:
        cells = [f"<th>{a}</th>"]
        for b in CONDITIONS:
            if a == b:
                val = 50.0
            else:
                sub = df[(df.metric == metric) & (df.condition_a == a) & (df.condition_b == b)]
                if len(sub):
                    val = float(sub.score_a.mean())
                else:
                    rev = df[(df.metric == metric) & (df.condition_a == b) & (df.condition_b == a)]
                    val = float(100 - rev.score_a.mean()) if len(rev) else float("nan")
            if math.isnan(val):
                color = "#f8fafc"
                txt = "-"
            else:
                color = heat_color(val)
                txt = f"{val:.1f}"
            cells.append(f'<td style="background:{color}">{txt}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"""
<h3>{metric}</h3>
<table class="heatmap">
<thead><tr><th>row beats col</th>{''.join(f'<th>{c}</th>' for c in CONDITIONS)}</tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
"""


def heat_color(val: float) -> str:
    # White -> Hanyang blue-ish as win rate increases.
    val = max(0, min(100, val)) / 100
    r = int(245 - 210 * val)
    g = int(248 - 115 * val)
    b = int(255 - 40 * val)
    return f"rgb({r},{g},{b})"


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows:
        df = df.head(max_rows)
    if df.empty:
        return "_No rows._"
    columns = [str(c) for c in df.columns]

    def fmt(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value).replace("\n", " ")

    rows = [[fmt(value) for value in row] for row in df.itertuples(index=False, name=None)]
    widths = [
        max(len(columns[i]), *(len(row[i]) for row in rows))
        for i in range(len(columns))
    ]
    header = "| " + " | ".join(columns[i].ljust(widths[i]) for i in range(len(columns))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(columns))) + " |"
    body = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(columns))) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def generate_report(data: dict[str, pd.DataFrame], condition_batches: dict[str, list[str]], ledger: Ledger) -> None:
    compute_results()
    pairwise = pd.read_csv(PAIRWISE_CSV_PATH)
    claims = pd.read_csv(CLAIM_METRICS_CSV_PATH)
    calls = pd.DataFrame(read_jsonl(CALL_LOG_PATH))
    answers = pd.DataFrame(read_jsonl(ANSWERS_PATH))

    condition_units = []
    for condition in CONDITIONS:
        if condition in condition_batches:
            condition_units.append({"condition": condition, "context_batches": len(condition_batches[condition])})
        elif condition == "SS":
            condition_units.append({"condition": condition, "context_batches": 1})
    condition_units_df = pd.DataFrame(condition_units)

    phase_cost = (
        calls.groupby("phase", dropna=False)
        .agg(
            calls=("phase", "count"),
            prompt_tokens=("prompt_tokens", "sum"),
            completion_tokens=("completion_tokens", "sum"),
            estimated_cost_usd=("estimated_cost_usd", "sum"),
            retries=("retry_count", "sum"),
        )
        .reset_index()
    )
    condition_cost = (
        calls.groupby("condition", dropna=False)
        .agg(
            calls=("phase", "count"),
            prompt_tokens=("prompt_tokens", "sum"),
            completion_tokens=("completion_tokens", "sum"),
            estimated_cost_usd=("estimated_cost_usd", "sum"),
            retries=("retry_count", "sum"),
        )
        .reset_index()
    )
    claim_summary = (
        claims.groupby("condition")
        .agg(
            avg_claims=("claim_count", "mean"),
            avg_clusters_t05=("clusters_t0.5", "mean"),
            avg_clusters_t06=("clusters_t0.6", "mean"),
            avg_clusters_t07=("clusters_t0.7", "mean"),
            avg_clusters_t08=("clusters_t0.8", "mean"),
        )
        .reset_index()
    )

    md = f"""# AI 시스템 반도체 특허 GraphRAG Paper Experiment 1/2 Pilot

## 1. 실험 개요

이 보고서는 GraphRAG 논문 *From Local to Global: A GraphRAG Approach to Query-Focused Summarization*의 Experiment 1/2 구조를 현재 AI 시스템 반도체 특허 데이터에 적용한 5문항 pilot 결과이다.

본 실험은 원논문의 125문항 전체 재현이 아니라 비용과 시간 제약을 고려한 pilot study이다. 따라서 결과는 통계적 우월성 입증이 아니라 실행 가능성, 비용, 시간, 답변 경향 확인으로 해석해야 한다.

## 2. 실험 조건

{markdown_table(condition_units_df)}

- `GR-L2`-`GR-L5`: 현재 GraphRAG 산출물의 community report level 2-5를 사용한 global map-reduce.
- `SS`: text-unit embedding 기반 semantic search baseline.
- `TS-full`: 전체 source text units를 대상으로 한 full map-reduce text summarization baseline.
- Judge: prompt-level metric-batch judge, 즉 질문 1개와 metric 1개마다 6개 조건 답변 전체를 넣고 15개 pairwise 비교를 한 번에 수행.

## 3. 비용 및 시간 로그

누적 추정 비용: `${ledger.cost_usd:.2f}`

### Phase별 비용

{markdown_table(phase_cost)}

### Condition별 비용

{markdown_table(condition_cost)}

## 4. Experiment 1: LLM-as-a-Judge 결과

아래 matrix는 원논문 Figure 2와 같은 방식으로 row condition이 column condition을 이긴 평균 win rate를 나타낸다. 자기 자신과의 비교는 50으로 표시했다.

"""
    for metric in METRICS:
        matrix_rows = []
        for a in CONDITIONS:
            row = {"condition": a}
            for b in CONDITIONS:
                if a == b:
                    row[b] = 50.0
                else:
                    sub = pairwise[(pairwise.metric == metric) & (pairwise.condition_a == a) & (pairwise.condition_b == b)]
                    if len(sub):
                        row[b] = round(float(sub.score_a.mean()), 2)
                    else:
                        rev = pairwise[(pairwise.metric == metric) & (pairwise.condition_a == b) & (pairwise.condition_b == a)]
                        row[b] = round(float(100 - rev.score_a.mean()), 2) if len(rev) else None
            matrix_rows.append(row)
        md += f"\n### {metric}\n\n{markdown_table(pd.DataFrame(matrix_rows))}\n"

    md += f"""

## 5. Experiment 2: Claim 기반 검증

원논문 Experiment 2와 같이 각 답변에서 factual claim을 추출하고, 평균 claim 수를 comprehensiveness proxy로, claim cluster 수를 diversity proxy로 사용했다.

{markdown_table(claim_summary)}

## 6. 답변 생성 요약

{markdown_table(answers[["question_id", "condition", "map_batches", "relevant_batches", "reduce_partials"]])}

## 7. Appendix 반영 내용

- Appendix C: query/evaluation context는 12K token batch로 구성했다. 원논문은 8K context를 최종 평가에 사용했지만, 현재 GraphRAG 설정과 기존 산출물 구조를 보존하기 위해 `global_search.max_context_tokens` 기본값인 12K에 맞추었다.
- Appendix E: entity/relationship extraction과 community report는 새 `workspace_patent_v3` GraphRAG 산출물을 사용했다. 답변 생성은 community reports 또는 source text를 map 단계에서 partial answer로 만들고 reduce 단계에서 최종 답변으로 합치는 방식으로 구현했다.
- Appendix F: `comprehensiveness`, `diversity`, `empowerment`, `directness` 네 기준을 그대로 사용했다.
- Appendix G: pairwise winner는 win=100, loss=0, tie=50으로 점수화했다. 5문항 pilot이므로 Wilcoxon/Holm-Bonferroni 검정은 보고서의 주 결론으로 사용하지 않는다.

## 8. 한계

- 질문 수가 5개이므로 원논문의 125문항 결과처럼 통계적으로 일반화할 수 없다.
- TS-full은 가장 비용과 시간이 큰 조건이다. 전체 125문항으로 확장하지 못한 가장 큰 이유는 전체 source text map-reduce의 비용과 실행 시간이다.
- Judge는 `gpt-4o-mini`를 사용했으므로 원논문 GPT-4 계열 judge와 평가 품질이 다를 수 있다.
- 현재 `GR-L2`-`GR-L5`는 원논문의 `C0`-`C3`와 동일한 hierarchy 이름이 아니다. 현재 산출물에 community report level 0-1이 없어 level 2-5를 사용했다.
- OpenRouter API 제한, retry, JSON parsing 실패가 결과 재현성과 비용에 영향을 줄 수 있다.
"""
    REPORT_MD_PATH.write_text(md, encoding="utf-8")

    heatmaps = "".join(heatmap_html(metric, pairwise) for metric in METRICS)
    html = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>GraphRAG Paper Experiment 1/2 Pilot</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Pretendard", sans-serif; margin: 40px; color: #111827; background: #ffffff; }}
h1, h2, h3 {{ color: #003478; }}
table {{ border-collapse: collapse; margin: 16px 0 28px; font-size: 13px; }}
th, td {{ border: 1px solid #d1d5db; padding: 7px 9px; text-align: right; }}
th {{ background: #f3f4f6; color: #111827; }}
td:first-child, th:first-child {{ text-align: left; }}
.heatmap td {{ min-width: 58px; font-weight: 600; }}
.note {{ padding: 12px 14px; background: #eff6ff; border-left: 4px solid #003478; }}
</style>
</head>
<body>
<h1>AI 시스템 반도체 특허 GraphRAG Paper Experiment 1/2 Pilot</h1>
<p class="note">누적 추정 비용: <strong>${ledger.cost_usd:.2f}</strong>. 이 결과는 5문항 pilot이며, 원논문 전체 재현이 아니다.</p>
<h2>Experiment 1 Heatmaps</h2>
{heatmaps}
<h2>Experiment 2 Claim Metrics</h2>
{claim_summary.to_html(index=False)}
<h2>Phase Cost</h2>
{phase_cost.to_html(index=False)}
<h2>Condition Cost</h2>
{condition_cost.to_html(index=False)}
<h2>Limitations</h2>
<ul>
<li>5문항 pilot이므로 통계적 검정력은 낮다.</li>
<li>TS-full은 비용과 시간이 커서 125문항 전체 확장 대상에서 제외한다.</li>
<li>Judge는 gpt-4o-mini를 사용해 원논문 GPT-4 judge와 다르다.</li>
<li>현재 community level은 GR-L2-L5이며 원논문 C0-C3와 직접 동일하지 않다.</li>
</ul>
</body>
</html>
"""
    REPORT_HTML_PATH.write_text(html, encoding="utf-8")


def estimate_total_calls(condition_batches: dict[str, list[str]], question_count: int, repeats: int) -> int:
    answer_calls_per_q = (
        sum(len(condition_batches[c]) + 1 for c in ["GR-L2", "GR-L3", "GR-L4", "GR-L5", "TS-full"])
        + 2  # SS embedding + answer
    )
    judge_calls = question_count * len(METRICS) * repeats
    claim_calls = question_count * len(CONDITIONS)
    return 1 + question_count * answer_calls_per_q + judge_calls + claim_calls


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=5)
    parser.add_argument("--judge-repeats", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    api_key = load_env()
    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=REQUEST_TIMEOUT_SEC,
    )
    tokenizer = tiktoken.get_encoding("o200k_base")
    ledger = Ledger()

    ledger.set_phase("load_data", "Reading parquet artifacts")
    data = load_data()
    condition_batches = build_condition_batches(data, tokenizer)
    ledger.total_planned_calls = estimate_total_calls(condition_batches, args.questions, args.judge_repeats)
    ledger.write_status()
    print(
        "[PLAN] "
        + ", ".join(f"{k}={len(v)} batches" for k, v in condition_batches.items())
        + f" | planned_calls≈{ledger.total_planned_calls}",
        flush=True,
    )
    if args.dry_run:
        return

    questions = await ensure_questions(client, ledger, tokenizer)
    questions = questions[: args.questions]
    await run_answers(client, ledger, tokenizer, questions, data, condition_batches, args.concurrency)
    await run_judgements(client, ledger, tokenizer, questions, args.judge_repeats)
    await run_claims(client, ledger, tokenizer)
    ledger.set_phase("report", "Computing CSV/HTML/MD outputs")
    generate_report(data, condition_batches, ledger)
    ledger.set_phase("complete", f"Report written: {REPORT_HTML_PATH}")
    print(f"[DONE] {REPORT_MD_PATH}", flush=True)
    print(f"[DONE] {REPORT_HTML_PATH}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
