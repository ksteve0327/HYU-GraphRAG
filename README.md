# HYU-GraphRAG

AI 시스템 반도체 특허 데이터를 대상으로 Microsoft GraphRAG 논문 **"From Local to Global: A GraphRAG Approach to Query-Focused Summarization"**을 읽고 구현한 포트폴리오 프로젝트입니다.

이 저장소의 목적은 논문의 핵심 구조인 **local/global graph-based summarization**, **계층 community report**, **query-focused summarization 평가 방식**을 실제 특허 데이터 분석 문제에 적용해 보는 것입니다. 단순히 GraphRAG를 실행한 것이 아니라, 특허 도메인에 맞는 entity/relationship 기준을 재설계하고, 논문 Experiment 1/2와 Appendix 분석 흐름을 축소 재현했습니다.

> Public repo 공개 범위: 최종 실험 workspace인 `workspace_patent_v3`만 포함합니다. API 키, `.env`, 원본/전처리 특허 CSV, GraphRAG parquet/lancedb/cache/log, raw LLM call logs는 저장소에 포함하지 않습니다.

## What This Project Implements

- GraphRAG 논문 구조를 특허 분석 도메인에 맞게 구현
- AI 시스템 반도체 특허 데이터 전처리 및 GraphRAG 입력 텍스트 구성
- 특허 전용 entity type, relationship type, community report 기준 설계
- `L0-L5` 계층 community report 생성 및 누락 검증
- IPC, 기술어, 출원인, 권리자 중심 네트워크 분석
- 논문 Experiment 1 방식의 `GR-L0/L1/L2/L3/L4/L5`, `SS`, `TS-full` 답변 비교
- 논문 Experiment 2 방식의 factual claim extraction 기반 분석
- 논문 4장, 5장, Appendix 내용을 v3 특허 데이터로 재구성한 보고서 작성
- 10개 예시 쿼리 smoke test로 GraphRAG 답변 정상성 확인

## Repository Scope

이 public snapshot은 포트폴리오 공개를 위한 안전 버전입니다.

```text
workspace_patent_v3/
  prompts/                         # 특허 도메인 GraphRAG 프롬프트
  reports/                         # 최종 Markdown/HTML 보고서와 생성 스크립트
  experiments/
    paper_exp12_v3/                # 논문 Experiment 1/2 pilot runner와 요약 결과
    query_smoke_test/              # 10개 예시 쿼리 답변 테스트
  report_visualizations/           # 네트워크 대시보드 생성 스크립트
  settings.yaml                    # GraphRAG v3 설정
  run_index.sh                     # indexing 실행 보조 스크립트
```

이전 실험 workspace(`workspace_patent_v2`, template workspace 등)는 GitHub 공개 repo에서 제외했습니다. 로컬에는 남길 수 있지만 public repo에는 최종 V3만 유지합니다.

## Main Reports

GitHub에서는 Markdown 보고서를 먼저 확인하는 것이 가장 빠릅니다.

- [GraphRAG v3 통합 보고서](workspace_patent_v3/reports/graphrag_main_report.md)
- [논문 4장/5장/Appendix v3 구현 보고서](workspace_patent_v3/reports/graphrag_paper_section45_appendix_report.md)
- [Experiment 1/2 pilot 보고서](workspace_patent_v3/experiments/paper_exp12_v3/graphrag_paper_exp12_v3_report.md)
- [10개 예시 쿼리 답변 테스트 보고서](workspace_patent_v3/experiments/query_smoke_test/query_smoke_test_report.md)

HTML 보고서는 clone 후 로컬 브라우저에서 열면 됩니다.

- `workspace_patent_v3/reports/graphrag_main_report.html`
- `workspace_patent_v3/reports/graphrag_paper_section45_appendix_report.html`
- `workspace_patent_v3/experiments/paper_exp12_v3/graphrag_paper_exp12_v3_report.html`
- `workspace_patent_v3/experiments/query_smoke_test/query_smoke_test_report.html`

## Result Snapshot

최종 공개 보고서 기준 요약입니다.

| Item | Result |
|---|---:|
| Text chunks | `8,341` |
| Text chunk tokens | `7,350,105` |
| Chunk setting | `1,200 tokens`, overlap `100` |
| GraphRAG communities | `8,167` |
| Community reports | `8,166` |
| L0/L1/L2/L4/L5 report completeness | `100%` |
| L3 missing report | `1` |
| Experiment 1/2 pilot questions | `5` |
| Conditions | `GR-L0/L1/L2/L3/L4/L5`, `SS`, `TS-full` |
| Judge calls | `100` |
| Pairwise comparisons | `2,800` |
| EXP input tokens | `47,473,263` |
| EXP output tokens | `513,016` |
| EXP estimated cost | `$7.4309` |
| Query smoke test | `10/10 passed` |

## Reproduction Outline

원본 특허 데이터와 API 키는 별도로 준비해야 합니다. 공개 저장소만으로는 동일한 indexing 산출물을 완전 재생성할 수 없습니다.

```bash
cd HYU-GraphRAG
cp workspace_patent_v3/.env.example workspace_patent_v3/.env
```

`.env`에는 OpenRouter 또는 OpenAI 호환 API 키를 입력합니다.

```bash
GRAPHRAG_API_KEY=<OPENROUTER_API_KEY>
```

GraphRAG indexing 실행:

```bash
./workspace_patent_v3/run_index.sh
```

보고서 재생성:

```bash
uv run python workspace_patent_v3/reports/build_graphrag_v3_report.py
uv run python workspace_patent_v3/reports/build_paper_section45_appendix_report.py
```

Experiment 1/2 pilot 재실행:

```bash
uv run python workspace_patent_v3/experiments/paper_exp12_v3/run_pilot.py --questions 5 --judge-repeats 5 --concurrency 2
```

10개 예시 쿼리 smoke test:

```bash
uv run python workspace_patent_v3/experiments/query_smoke_test/run_query_smoke_test.py
```

## Data And Security Policy

다음 항목은 public repo에 커밋하지 않습니다.

- `workspace_patent_v*/.env`
- `workspace_patent_v*/input/`
- `workspace_patent_v*/output/`
- `workspace_patent_v*/cache/`
- `workspace_patent_v*/logs/`
- `workspace_patent_v*/experiments/**/call_logs.jsonl`
- `workspace_patent_v*/experiments/**/answers*.jsonl`
- `workspace_patent_v*/experiments/**/judgements*.jsonl`
- `workspace_patent_v*/experiments/**/claims*.jsonl`
- `workspace_patent_v*/report_visualizations/*network_data.json`

이 정책은 `.gitignore`에 반영되어 있으며, GitHub 공개 전 API 키 패턴과 제외 경로를 별도로 검사했습니다.

## Limitations

- 전체 논문 재현이 아니라, 비용과 시간 제약을 고려한 `5`문항 pilot입니다.
- 원본 특허 데이터와 GraphRAG raw output은 공개하지 않으므로, 보고서는 요약 결과 중심으로 포함했습니다.
- `L3` community report에서 1개 누락이 확인되었고, 최종 보고서에는 해당 한계가 반영되어 있습니다.
- LLM-as-a-Judge 결과는 모델, 프롬프트, retry 정책에 영향을 받을 수 있습니다.

## Reference

- Darren Edge et al., **From Local to Global: A GraphRAG Approach to Query-Focused Summarization**, arXiv:2404.16130.
- GraphRAG 공식 구현 및 논문 구조를 참고해 특허 도메인용 실험 pipeline으로 재구성했습니다.
