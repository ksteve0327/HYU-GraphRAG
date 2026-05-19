#!/usr/bin/env python3
"""Prepare a reduced patent CSV for a fresh GraphRAG workspace."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_SOURCE = Path(
    "/Users/dabeenkim/Documents/GitHub/2025CPU/데이터/GraphRAG용/data.csv"
)
DEFAULT_WORKSPACE = Path("workspace_patent_v2")
OUTPUT_FILENAME = "patent_graphrag_input_v2.csv"

CATEGORY_NAMES = {
    "AA": "AI 코어 및 가속기",
    "AB": "제조 및 패키징",
    "AC": "시스템 통합 및 데이터 관리",
    "AD": "시스템 연동 및 플랫폼 통합",
}

SUBCATEGORY_NAMES = {
    "AAA": "병렬연산 아키텍처",
    "AAB": "텐서 및 병렬 연산 최적화",
    "AAC": "뉴로모픽 연산 아키텍처",
    "AAD": "신경망 연산 가속기",
    "AAE": "응용 영역 특화 AI 엔진",
    "ABA": "미세공정 및 소자 기술",
    "ABB": "3D 패키징 및 집적 기술",
    "ABC": "칩렛 및 인터커넥트 기술",
    "ABD": "방열 및 전력 관리 기술",
    "ABE": "전극 및 배선 구조 기술",
    "ACA": "온칩 메모리 아키텍처",
    "ACB": "PIM 및 근접 메모리 기술",
    "ACC": "HBM 및 고속 메모리 인터페이스",
    "ADC": "플랫폼 관리 및 최적화 기술",
    "ADD": "이기종 시스템 통합 기술",
}

IPC_DESCRIPTIONS = {
    "G06N-003/08": "neural-network learning methods",
    "G06N-003/063": "hardware or physical implementation of neural networks",
    "G06N-003/04": "neural-network architecture and topology",
    "G06N-003/082": "neural-network learning method optimization",
    "G06N-003/084": "neural-network learning method optimization",
    "G06N-003/0464": "convolutional neural-network architecture",
    "G06N-003/045": "neural-network architecture and model structure",
    "G06N-003/0495": "recurrent or feedback neural-network architecture",
    "G06N-003/065": "neural-network hardware arrangements",
    "G06N-020/00": "machine learning",
    "G06F-003/06": "digital data processing storage input/output arrangements",
    "G06F-017/16": "matrix or vector computation",
    "G06F-009/30": "instruction execution and processor control",
    "G06F-009/50": "resource allocation in digital computing systems",
    "G06F-007/544": "arithmetic or numerical processing operations",
    "G06F-015/78": "digital computer or processor architecture",
    "G06F-009/48": "program scheduling or task management",
    "G06F-013/16": "data transfer between memories or processors",
    "G06F-009/38": "processor pipeline or instruction control",
    "G06F-017/15": "array, matrix, or table data processing",
    "G06F-008/41": "software compilation or code generation",
    "G06F-013/40": "interconnection or bus data transfer",
    "G06V-010/82": "image or video recognition using neural networks",
    "G06K-009/00": "pattern recognition",
    "H01L-025/065": "semiconductor device assemblies and packages",
    "H01L-029/66": "semiconductor device structures",
    "H01L-029/78": "field-effect transistor devices",
    "H01L-023/00": "semiconductor device details and packages",
    "H01L-029/06": "semiconductor device body or junction structures",
}

IPC_FAMILY_DESCRIPTIONS = {
    "G06N": "computer systems based on specific computational models, including neural networks and machine learning",
    "G06F": "electric digital data processing, including processor, memory, software, and computing architecture",
    "G06V": "image or video recognition and understanding",
    "G06K": "data recognition, pattern recognition, or data input/output handling",
    "H01L": "semiconductor devices, device structures, packaging, and integrated circuits",
    "G11C": "static stores and semiconductor memory devices",
    "H04L": "digital information transmission and communication networks",
}

TEXT_FIELDS = [
    ("특허ID", "patent_id"),
    ("발명의 명칭", "발명의 명칭"),
    ("기술 도메인", "기술도메인"),
    ("중분류", "중분류_표시"),
    ("소분류", "소분류_표시"),
    ("메인 IPC", "메인 IPC"),
    ("메인 IPC 설명", "메인 IPC 설명"),
    ("전체 IPC", "전체 IPC"),
    ("전체 IPC 설명", "전체 IPC 설명"),
    ("메인 CPC", "메인 CPC"),
    ("전체 CPC", "전체 CPC"),
    ("출원인", "출원인정규화"),
    ("현재권리자", "현재권리자정규화"),
    ("출원인 유형", "출원인유형"),
    ("현재권리자 유형", "현재권리자유형"),
    ("국가코드", "국가코드"),
    ("출원인 국적", "출원인 국적"),
    ("현재권리자 국적", "현재권리자 국적"),
    ("출원일", "출원일"),
    ("출원연도", "출원연도"),
    ("법적상태", "법적상태"),
    ("기술 목적", "AI요약(목적)"),
    ("해결수단", "AI요약(솔루션)"),
    ("목적과 솔루션 요약", "AI요약(목적+솔루션)"),
    ("요약", "요약"),
    ("대표청구항", "대표청구항_GraphRAG"),
    ("국책과제", "국책과제_표시"),
]

OUTPUT_COLUMNS = [
    "patent_id",
    "출원번호",
    "공개번호",
    "등록번호",
    "발명의 명칭",
    "요약",
    "AI요약(목적)",
    "AI요약(솔루션)",
    "AI요약(목적+솔루션)",
    "대표청구항",
    "대표청구항_GraphRAG",
    "중분류",
    "중분류명",
    "소분류",
    "소분류명",
    "메인 IPC",
    "메인 IPC 설명",
    "전체 IPC",
    "전체 IPC 설명",
    "메인 CPC",
    "전체 CPC",
    "출원인정리",
    "출원인정규화",
    "출원인유형",
    "현재권리자정리",
    "현재권리자정규화",
    "현재권리자유형",
    "국가코드",
    "출원인 국적",
    "현재권리자 국적",
    "출원일",
    "출원연도",
    "공개일",
    "등록일",
    "법적상태",
    "특허/실용구분",
    "청구항 수",
    "피인용문헌 수",
    "인용문헌수",
    "특허인용 수",
    "비특허인용 수",
    "keywert family 국가수",
    "keywert family 문헌수",
    "keywert family 국가별수",
    "3극출원여부(EPO simple)",
    "과제고유번호",
    "부처명",
    "연구관리전문기관",
    "연구사업명",
    "연구과제명",
    "주관기관",
    "연구시작일",
    "연구종료일",
    "graphrag_text",
]


def clean(value: object) -> str:
    """Normalize blank-like values while preserving Korean patent text."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "-", "nan", "none", "null"}:
        return ""
    return " ".join(text.split())


def first_nonempty(row: pd.Series, columns: Iterable[str]) -> str:
    for column in columns:
        if column in row:
            value = clean(row[column])
            if value:
                return value
    return ""


def truncate_text(value: object, max_chars: int = 1800) -> str:
    text = clean(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " ..."


def code_with_name(code: str, mapping: dict[str, str]) -> str:
    code = clean(code)
    if not code:
        return ""
    name = mapping.get(code)
    return f"{code} - {name}" if name else code


def extract_ipc_codes(value: object) -> list[str]:
    text = clean(value)
    if not text:
        return []
    codes = re.findall(r"[A-HY]\d{2}[A-Z]-\d{3}/\d+", text)
    seen = set()
    unique_codes = []
    for code in codes:
        if code not in seen:
            unique_codes.append(code)
            seen.add(code)
    return unique_codes


def describe_ipc_code(code: str) -> str:
    code = clean(code)
    if not code:
        return ""
    exact = IPC_DESCRIPTIONS.get(code)
    if exact:
        return exact
    family = code.split("-")[0] if "-" in code else code[:4]
    return IPC_FAMILY_DESCRIPTIONS.get(family, "patent classification code")


def describe_ipc_list(value: object, max_codes: int = 8) -> str:
    codes = extract_ipc_codes(value)
    if not codes:
        return ""
    parts = [f"{code}: {describe_ipc_code(code)}" for code in codes[:max_codes]]
    if len(codes) > max_codes:
        parts.append(f"+{len(codes) - max_codes} more IPC codes")
    return "; ".join(parts)


def make_project_text(row: pd.Series) -> str:
    fields = [
        ("과제고유번호", clean(row.get("과제고유번호"))),
        ("부처명", clean(row.get("부처명"))),
        ("연구관리전문기관", clean(row.get("연구관리전문기관"))),
        ("연구사업명", clean(row.get("연구사업명"))),
        ("연구과제명", clean(row.get("연구과제명"))),
        ("주관기관", clean(row.get("주관기관"))),
        ("연구기간", " ~ ".join(
            value
            for value in [
                clean(row.get("연구시작일")),
                clean(row.get("연구종료일")),
            ]
            if value
        )),
    ]
    parts = [f"{label}: {value}" for label, value in fields if value]
    return "; ".join(parts)


def make_graphrag_text(row: pd.Series) -> str:
    lines = []
    for label, column in TEXT_FIELDS:
        value = clean(row.get(column))
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


def prepare_dataframe(source: Path) -> pd.DataFrame:
    df = pd.read_csv(source, encoding="utf-8-sig", dtype=str, low_memory=False)
    df = df.fillna("")
    df.columns = [str(column).strip() for column in df.columns]

    # Remove the trailing empty row that appears in the original export.
    df = df[
        df.apply(
            lambda row: bool(
                clean(row.get("출원번호"))
                or clean(row.get("발명의 명칭"))
                or clean(row.get("요약"))
            ),
            axis=1,
        )
    ].copy()

    for column in OUTPUT_COLUMNS:
        if column not in df.columns and column not in {
            "patent_id",
            "중분류명",
            "소분류명",
            "메인 CPC",
            "메인 IPC 설명",
            "전체 IPC 설명",
            "출원인정규화",
            "현재권리자정규화",
            "대표청구항_GraphRAG",
            "graphrag_text",
        }:
            df[column] = ""

    df["patent_id"] = df.apply(
        lambda row: first_nonempty(row, ["출원번호", "공개/등록번호", "공개번호", "등록번호", "No."]),
        axis=1,
    )
    df["기술도메인"] = "AI 시스템 반도체"
    df["중분류"] = df["중분류"].map(clean)
    df["소분류"] = df["소분류"].map(clean)
    df["중분류명"] = df["중분류"].map(CATEGORY_NAMES).fillna("")
    df["소분류명"] = df["소분류"].map(SUBCATEGORY_NAMES).fillna("")
    df["중분류_표시"] = df["중분류"].map(lambda code: code_with_name(code, CATEGORY_NAMES))
    df["소분류_표시"] = df["소분류"].map(lambda code: code_with_name(code, SUBCATEGORY_NAMES))
    df["메인 IPC 설명"] = df["메인 IPC"].map(lambda code: describe_ipc_code(clean(code)))
    df["전체 IPC 설명"] = df["전체 IPC"].map(describe_ipc_list)

    if "메인 CPC" not in df.columns or not df["메인 CPC"].map(clean).any():
        df["메인 CPC"] = df.get("메인 CPC.1", "")
    else:
        df["메인 CPC"] = df.apply(lambda row: first_nonempty(row, ["메인 CPC", "메인 CPC.1"]), axis=1)

    df["출원인정규화"] = df.apply(
        lambda row: first_nonempty(row, ["출원인정리", "출원인", "제1출원인"]),
        axis=1,
    )
    df["현재권리자정규화"] = df.apply(
        lambda row: first_nonempty(row, ["현재권리자정리", "현재권리자", "출원인정규화"]),
        axis=1,
    )
    df["대표청구항_GraphRAG"] = df["대표청구항"].map(truncate_text)
    df["국책과제_표시"] = df.apply(make_project_text, axis=1)
    df["graphrag_text"] = df.apply(make_graphrag_text, axis=1)

    return df[OUTPUT_COLUMNS].copy()


def write_settings(workspace: Path) -> None:
    source_settings = Path("workspace/settings.yaml")
    target_settings = workspace / "settings.yaml"
    if not source_settings.exists():
        return
    text = source_settings.read_text(encoding="utf-8")
    escaped_output_filename = OUTPUT_FILENAME.replace(".", "\\.")
    text = text.replace(
        'file_pattern: "patent_graphrag_input_with_text\\\\.csv"',
        f"file_pattern: '{escaped_output_filename}'",
    )
    text = text.replace(
        "entity_types: [organization,person,geo,event]",
        "entity_types: [organization,person,geo,technology,component,process,material,application,patent_class,product]",
    )
    text = text.replace(
        "embed_text:\n  embedding_model_id: default_embedding_model",
        "embed_text:\n  embedding_model_id: default_embedding_model\n  batch_size: 4\n  batch_max_tokens: 2000",
    )
    target_settings.write_text(text, encoding="utf-8")


def copy_prompts(workspace: Path) -> None:
    source_prompts = Path("workspace/prompts")
    target_prompts = workspace / "prompts"
    if source_prompts.exists():
        shutil.copytree(source_prompts, target_prompts, dirs_exist_ok=True)


def write_patent_extract_prompt(workspace: Path) -> None:
    prompt_dir = workspace / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    prompt = """-Goal-
Given an AI system semiconductor patent record and a list of entity types, identify patent-domain entities and the relationships among them.

-Patent Domain Entity Rules-
Use the entity types exactly from this list: [{entity_types}]

Entity type guidance:
- organization: applicants, assignees, current rights holders, universities, research institutes, companies, and government agencies.
- person: named inventors or researchers only when they are explicitly important in the text.
- geo: countries, regions, or jurisdictions.
- technology: technical concepts such as neural network accelerator, processing-in-memory, chiplet interconnect, HBM interface, scheduling, compression, quantization, compiler optimization, or machine learning model.
- component: hardware or system parts such as processor, neural processing unit, processing element, memory, cache, bus, interconnect, electrode, wiring, package, or sensor.
- process: methods, operations, algorithms, flows, manufacturing processes, training/inference steps, data movement, or resource allocation.
- material: semiconductor or packaging materials when explicitly mentioned.
- application: target use cases such as image recognition, autonomous driving, cloud inference, edge AI, memory system, or data center.
- patent_class: classification codes and their meanings, including 중분류, 소분류, IPC, CPC, AA, AAD, G06N-003/08, and expanded classification names.
- product: named chips, platforms, devices, processors, engines, or modules.

Important extraction constraints:
- Do not classify technologies, devices, methods, classification codes, IPC/CPC codes, or generic patent terms as organization, person, geo, or event.
- Prefer normalized applicant and assignee names when provided, e.g. 출원인정규화 and 현재권리자정규화.
- Treat Korean and English aliases in the same row as the same entity when the normalized name is explicit.
- Preserve patent classification codes exactly. For example, keep AAD and G06N-003/08 as entity names or include them in the description.
- Extract relationships that explain patent meaning, not just co-occurrence. Useful relationships include:
  - an organization develops, owns, files, or focuses on a technology;
  - a technology uses, improves, accelerates, compresses, schedules, stores, computes, controls, or integrates a component/process;
  - a patent_class covers or is associated with a technology/application;
  - a component enables an application or supports a process;
  - a process improves performance, power efficiency, memory bandwidth, latency, accuracy, or integration.
- Avoid very generic entities such as DEVICE, METHOD, SYSTEM, DATA, and APPARATUS unless they are part of a specific technical phrase.

-Steps-
1. Identify all entities. For each identified entity, extract:
- entity_name: concise entity name, capitalized in English when possible. Preserve official codes such as AAD, G06N-003/08, and H01L-025/065.
- entity_type: one of [{entity_types}]
- entity_description: a comprehensive patent-domain description of the entity's role in the record.
Format each entity as ("entity"<|><entity_name><|><entity_type><|><entity_description>)

2. Identify all clearly meaningful pairs of related entities from step 1. For each relationship, extract:
- source_entity
- target_entity
- relationship_description: explain the technical, ownership, classification, or application relationship.
- relationship_strength: a numeric score from 1 to 10.
Format each relationship as ("relationship"<|><source_entity><|><target_entity><|><relationship_description><|><relationship_strength>)

3. Return output in English as a single list. Use **##** as the list delimiter.

4. When finished, output <|COMPLETE|>

######################
-Example-
######################
Entity_types: organization,technology,component,process,application,patent_class,product
Text:
특허ID: 2025-0000001
발명의 명칭: Neural processing device and method for converting data
기술 도메인: AI 시스템 반도체
중분류: AA - AI 코어 및 가속기
소분류: AAD - 신경망 연산 가속기
메인 IPC: G06N-003/063
메인 IPC 설명: hardware or physical implementation of neural networks
출원인: Samsung Electronics
기술 목적: reduce memory bandwidth and improve neural network inference efficiency
해결수단: processing elements convert activation data and perform parallel multiply-accumulate operations.
대표청구항: A neural processing unit includes a processing element array, local memory, and a data conversion circuit configured to convert activation data before inference computation.
######################
Output:
("entity"<|>SAMSUNG ELECTRONICS<|>organization<|>Samsung Electronics is the normalized applicant for an AI system semiconductor patent)
##
("entity"<|>NEURAL PROCESSING UNIT<|>product<|>The neural processing unit is the patented AI semiconductor device for neural network inference)
##
("entity"<|>PROCESSING ELEMENT ARRAY<|>component<|>The processing element array performs parallel multiply-accumulate operations in the neural processing unit)
##
("entity"<|>DATA CONVERSION CIRCUIT<|>component<|>The data conversion circuit converts activation data before inference computation to reduce bandwidth or improve efficiency)
##
("entity"<|>NEURAL NETWORK INFERENCE<|>process<|>Neural network inference is the target computation accelerated by the neural processing unit)
##
("entity"<|>AAD<|>patent_class<|>AAD is the subcategory for neural network accelerators)
##
("entity"<|>G06N-003/063<|>patent_class<|>G06N-003/063 covers hardware or physical implementation of neural networks)
##
("relationship"<|>SAMSUNG ELECTRONICS<|>NEURAL PROCESSING UNIT<|>Samsung Electronics is the applicant for a patent describing the neural processing unit<|>8)
##
("relationship"<|>NEURAL PROCESSING UNIT<|>PROCESSING ELEMENT ARRAY<|>The neural processing unit includes a processing element array for parallel computation<|>9)
##
("relationship"<|>DATA CONVERSION CIRCUIT<|>NEURAL NETWORK INFERENCE<|>The data conversion circuit prepares activation data before neural network inference computation<|>8)
##
("relationship"<|>AAD<|>NEURAL PROCESSING UNIT<|>The AAD subcategory identifies the patent as a neural network accelerator technology<|>7)
##
("relationship"<|>G06N-003/063<|>NEURAL PROCESSING UNIT<|>The IPC code classifies the invention as neural-network hardware implementation<|>7)
<|COMPLETE|>

######################
-Real Data-
######################
Entity_types: {entity_types}
Text: {input_text}
######################
Output:"""
    (prompt_dir / "extract_graph.txt").write_text(prompt, encoding="utf-8")


def write_workspace_helpers(workspace: Path) -> None:
    (workspace / ".env.example").write_text(
        "GRAPHRAG_API_KEY=<OPENROUTER_API_KEY>\n",
        encoding="utf-8",
    )
    (workspace / ".gitignore").write_text(
        ".env\ncache/\nlogs/\noutput/\n*.log\n",
        encoding="utf-8",
    )


def write_readme(workspace: Path, source: Path, output_csv: Path, row_count: int, col_count: int) -> None:
    readme = f"""# Patent GraphRAG Workspace V2

이 폴더는 AI 시스템 반도체 특허 원본 CSV에서 GraphRAG 입력에 필요한 컬럼만 줄여서 만든 새 workspace입니다.

## 생성 결과

- 원본 CSV: `{source}`
- 입력 CSV: `{output_csv}`
- 행 수: `{row_count:,}`
- 컬럼 수: `{col_count:,}`
- GraphRAG 텍스트 컬럼: `graphrag_text`
- 제목 컬럼: `발명의 명칭`

## 유지한 주요 컬럼

- 특허 식별: `patent_id`, `출원번호`, `공개번호`, `등록번호`
- 기술 텍스트: `발명의 명칭`, `요약`, `AI요약(목적)`, `AI요약(솔루션)`, `AI요약(목적+솔루션)`, `대표청구항_GraphRAG`
- 기존 분류체계: `중분류`, `중분류명`, `소분류`, `소분류명`, `메인 IPC`, `전체 IPC`, `메인 CPC`, `전체 CPC`
- IPC 의미 보강: `메인 IPC 설명`, `전체 IPC 설명`
- 권리자/출원인: `출원인정규화`, `현재권리자정규화`, `출원인유형`, `현재권리자유형`, `국가코드`, `출원인 국적`
- 분석 메타데이터: `출원일`, `출원연도`, `법적상태`, `청구항 수`, 인용/피인용/family 관련 컬럼
- 국책과제 연결 정보: `과제고유번호`, `부처명`, `연구사업명`, `연구과제명`, `주관기관`

## 제외한 대표 컬럼

- URL: `상세보기링크`, `원문PDF링크`
- 주소/대리인/발명자 원문처럼 GraphRAG 엔티티를 흐릴 수 있는 행정성 컬럼
- `독립항`: 너무 길어 토큰 비용과 노이즈가 커서 이번 입력에서는 제외
- 비어 있는 컬럼과 원문 번호 목록 중심의 긴 citation 컬럼

## 기존 문제점 반영 상태

| 문제점 | 반영 내용 |
| --- | --- |
| 기술어가 `ORGANIZATION`/`EVENT`로 잡힘 | `entity_types`를 특허 도메인 중심으로 변경하고 `prompts/extract_graph.txt`를 특허 전용 프롬프트로 교체 |
| `AA`, `AAD`, `G06N-003/08` 의미 약함 | `중분류명`, `소분류명`, `메인 IPC 설명`, `전체 IPC 설명`을 `graphrag_text`에 포함 |
| 출원인명이 분리됨 | `출원인정규화`, `현재권리자정규화`를 우선 사용 |
| 커뮤니티가 출원인 중심으로 쏠림 | 기술 목적, 해결수단, 대표청구항, 기술/부품/공정 entity type을 함께 넣어 기술 중심 관계를 유도 |
| CSV 입력 오류 | `input.file_pattern`, `title_column`, `text_column`, `encoding`을 새 CSV에 맞춤 |
| API 키 오류 | `.env.example`만 제공하고 실제 `.env`는 사용자가 직접 생성하도록 분리 |

## 실행 방법

`.env` 파일은 API 키가 들어가므로 자동 복사하지 않았습니다. 실행 전에 이 폴더 안에 직접 넣어야 합니다.

```bash
cd /Users/dabeenkim/Documents/GitHub/HYU-Graphrag
open workspace_patent_v2
```

`workspace_patent_v2/.env`에 아래처럼 입력합니다.

```bash
GRAPHRAG_API_KEY=여기에_오픈라우터_API_KEY
```

그 다음 실행합니다.

```bash
uv run graphrag index --root ./workspace_patent_v2
```
"""
    (workspace / "README.md").write_text(readme, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser()
    workspace = args.workspace
    input_dir = workspace / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    reduced = prepare_dataframe(source)
    output_csv = input_dir / OUTPUT_FILENAME
    reduced.to_csv(output_csv, index=False, encoding="utf-8-sig")

    write_settings(workspace)
    copy_prompts(workspace)
    write_patent_extract_prompt(workspace)
    write_workspace_helpers(workspace)
    write_readme(workspace, source, output_csv, len(reduced), len(reduced.columns))

    print(f"created={output_csv}")
    print(f"rows={len(reduced)}")
    print(f"columns={len(reduced.columns)}")
    print(f"workspace={workspace}")


if __name__ == "__main__":
    main()
