# workspace_patent_v3

AI 시스템 반도체 특허 데이터를 GraphRAG로 분석하기 위한 최종 v3 workspace입니다. 이전 실험에서 확인된 L0/L1 community report 누락 문제를 해결하기 위해 GraphRAG 설정을 조정하고, 논문식 Experiment 1/2 pilot 및 답변 smoke test까지 수행했습니다.

## Scope

- 입력 데이터: AI 시스템 반도체 특허 6,645건
- GraphRAG chunking: `size=1200`, `overlap=100`
- Entity types: `organization`, `person`, `geo`, `technology`, `component`, `process`, `material`, `application`, `patent_class`, `product`
- Experiment conditions: `GR-L0`, `GR-L1`, `GR-L2`, `GR-L3`, `GR-L4`, `GR-L5`, `SS`, `TS-full`
- Judge metrics: `comprehensiveness`, `diversity`, `empowerment`, `directness`

## Included In Git

- `prompts/`: 특허 도메인 entity/relationship/community/query 프롬프트
- `settings.yaml`: v3 GraphRAG 설정
- `run_index.sh`: indexing 실행 보조 스크립트
- `reports/`: 최종 보고서와 보고서 생성 스크립트
- `experiments/paper_exp12_v3/run_pilot.py`: 논문 Experiment 1/2 pilot runner
- `experiments/query_smoke_test/run_query_smoke_test.py`: 10문항 답변 smoke test runner
- 요약 Markdown/HTML 보고서

## Excluded From Git

아래 파일은 보안 또는 데이터 공개 문제 때문에 커밋하지 않습니다.

- `.env`
- `input/`
- `output/`
- `cache/`
- `logs/`
- `experiments/**/answers.jsonl`
- `experiments/**/map_outputs.jsonl`
- `experiments/**/judgements.jsonl`
- `experiments/**/claims.jsonl`
- `experiments/**/call_logs.jsonl`
- `report_visualizations/graphrag_v3_network_data.json`
- `report_visualizations/graphrag_v3_network_dashboard.html`

## Main Reports

- `reports/graphrag_paper_section45_appendix_report.md`
- `reports/graphrag_main_report.md`
- `experiments/query_smoke_test/query_smoke_test_report.md`
- `experiments/paper_exp12_v3/graphrag_paper_exp12_v3_report.md`

## Run

```bash
cd /path/to/HYU-Graphrag
cp workspace_patent_v3/.env.example workspace_patent_v3/.env
```

`workspace_patent_v3/.env`:

```bash
GRAPHRAG_API_KEY=your_openrouter_key
```

Indexing:

```bash
./workspace_patent_v3/run_index.sh
```

Report generation:

```bash
uv run python workspace_patent_v3/reports/build_graphrag_v3_report.py
uv run python workspace_patent_v3/reports/build_paper_section45_appendix_report.py
```

Experiment 1/2 pilot:

```bash
uv run python workspace_patent_v3/experiments/paper_exp12_v3/run_pilot.py --questions 5 --judge-repeats 5 --concurrency 2
```

Query smoke test:

```bash
uv run python workspace_patent_v3/experiments/query_smoke_test/run_query_smoke_test.py
```
