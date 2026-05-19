# AI 시스템 반도체 특허 GraphRAG Paper Experiment 1/2 Pilot

## 1. 실험 개요

이 보고서는 GraphRAG 논문 *From Local to Global: A GraphRAG Approach to Query-Focused Summarization*의 Experiment 1/2 구조를 현재 AI 시스템 반도체 특허 데이터에 적용한 5문항 pilot 결과이다.

본 실험은 원논문의 125문항 전체 재현이 아니라 비용과 시간 제약을 고려한 pilot study이다. 따라서 결과는 통계적 우월성 입증이 아니라 실행 가능성, 비용, 시간, 답변 경향 확인으로 해석해야 한다.

## 2. 실험 조건

| condition | context_batches |
| --------- | --------------- |
| GR-L0     | 1               |
| GR-L1     | 7               |
| GR-L2     | 30              |
| GR-L3     | 41              |
| GR-L4     | 42              |
| GR-L5     | 42              |
| SS        | 1               |
| TS-full   | 630             |

- `GR-L2`-`GR-L5`: 현재 GraphRAG 산출물의 community report level 2-5를 사용한 global map-reduce.
- `SS`: text-unit embedding 기반 semantic search baseline.
- `TS-full`: 전체 source text units를 대상으로 한 full map-reduce text summarization baseline.
- Judge: prompt-level metric-batch judge, 즉 질문 1개와 metric 1개마다 6개 조건 답변 전체를 넣고 15개 pairwise 비교를 한 번에 수행.

## 3. 비용 및 시간 로그

누적 추정 비용: `$7.43`

### Phase별 비용

| phase               | calls | prompt_tokens | completion_tokens | estimated_cost_usd | retries |
| ------------------- | ----- | ------------- | ----------------- | ------------------ | ------- |
| claim_extraction    | 40    | 44321         | 20389             | 0.0189             | 0       |
| embedding           | 5     | 143           | 0                 | 0                  | 0       |
| judge               | 100   | 875415        | 95642             | 0.1887             | 0       |
| map                 | 3967  | 46313489      | 356326            | 7.1607             | 3       |
| question_generation | 1     | 153           | 189               | 0.0023             | 0       |
| reduce              | 35    | 182418        | 36584             | 0.0493             | 0       |
| ss_answer           | 5     | 57324         | 3886              | 0.0109             | 0       |

### Condition별 비용

| condition            | calls | prompt_tokens | completion_tokens | estimated_cost_usd | retries |
| -------------------- | ----- | ------------- | ----------------- | ------------------ | ------- |
| GR-L0                | 15    | 30362         | 8000              | 0.0094             | 0       |
| GR-L1                | 45    | 432735        | 13857             | 0.0732             | 0       |
| GR-L2                | 160   | 1841309       | 31475             | 0.2951             | 0       |
| GR-L3                | 215   | 2473215       | 39427             | 0.3946             | 0       |
| GR-L4                | 221   | 2560446       | 45945             | 0.4116             | 2       |
| GR-L5                | 220   | 2544744       | 44422             | 0.4084             | 0       |
| SS                   | 15    | 61826         | 6517              | 0.0132             | 0       |
| TS-full              | 3161  | 36653058      | 227542            | 5.6344             | 1       |
| comprehensiveness:r1 | 5     | 43792         | 4793              | 0.0094             | 0       |
| comprehensiveness:r2 | 5     | 43792         | 4848              | 0.0095             | 0       |
| comprehensiveness:r3 | 5     | 43792         | 4887              | 0.0095             | 0       |
| comprehensiveness:r4 | 5     | 43792         | 4857              | 0.0095             | 0       |
| comprehensiveness:r5 | 5     | 43792         | 4837              | 0.0095             | 0       |
| directness:r1        | 5     | 43757         | 4726              | 0.0094             | 0       |
| directness:r2        | 5     | 43757         | 4611              | 0.0093             | 0       |
| directness:r3        | 5     | 43757         | 4658              | 0.0094             | 0       |
| directness:r4        | 5     | 43757         | 4711              | 0.0094             | 0       |
| directness:r5        | 5     | 43757         | 4644              | 0.0093             | 0       |
| diversity:r1         | 5     | 43782         | 4763              | 0.0094             | 0       |
| diversity:r2         | 5     | 43782         | 4852              | 0.0095             | 0       |
| diversity:r3         | 5     | 43782         | 4881              | 0.0095             | 0       |
| diversity:r4         | 5     | 43782         | 4881              | 0.0095             | 0       |
| diversity:r5         | 5     | 43782         | 4803              | 0.0094             | 0       |
| empowerment:r1       | 5     | 43752         | 4767              | 0.0094             | 0       |
| empowerment:r2       | 5     | 43752         | 4784              | 0.0094             | 0       |
| empowerment:r3       | 5     | 43752         | 4694              | 0.0094             | 0       |
| empowerment:r4       | 5     | 43752         | 4746              | 0.0094             | 0       |
| empowerment:r5       | 5     | 43752         | 4899              | 0.0095             | 0       |
|                      | 1     | 153           | 189               | 0.0023             | 0       |

## 4. Experiment 1: LLM-as-a-Judge 결과

아래 matrix는 원논문 Figure 2와 같은 방식으로 row condition이 column condition을 이긴 평균 win rate를 나타낸다. 자기 자신과의 비교는 50으로 표시했다.


### comprehensiveness

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --------- | ----- | ----- | ----- | ----- | ----- | ----- | -- | ------- |
| GR-L0     | 50    | 0     | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L1     | 100   | 50    | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L2     | 100   | 100   | 50    | 0     | 0     | 0     | 0  | 0       |
| GR-L3     | 100   | 100   | 100   | 50    | 0     | 0     | 0  | 0       |
| GR-L4     | 100   | 100   | 100   | 100   | 50    | 0     | 0  | 0       |
| GR-L5     | 100   | 100   | 100   | 100   | 100   | 50    | 0  | 0       |
| SS        | 100   | 100   | 100   | 100   | 100   | 100   | 50 | 12      |
| TS-full   | 100   | 100   | 100   | 100   | 100   | 100   | 88 | 50      |

### diversity

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --------- | ----- | ----- | ----- | ----- | ----- | ----- | -- | ------- |
| GR-L0     | 50    | 0     | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L1     | 100   | 50    | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L2     | 100   | 100   | 50    | 0     | 0     | 0     | 0  | 0       |
| GR-L3     | 100   | 100   | 100   | 50    | 0     | 0     | 0  | 0       |
| GR-L4     | 100   | 100   | 100   | 100   | 50    | 0     | 0  | 0       |
| GR-L5     | 100   | 100   | 100   | 100   | 100   | 50    | 0  | 0       |
| SS        | 100   | 100   | 100   | 100   | 100   | 100   | 50 | 14      |
| TS-full   | 100   | 100   | 100   | 100   | 100   | 100   | 86 | 50      |

### empowerment

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --------- | ----- | ----- | ----- | ----- | ----- | ----- | -- | ------- |
| GR-L0     | 50    | 0     | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L1     | 100   | 50    | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L2     | 100   | 100   | 50    | 0     | 0     | 0     | 0  | 0       |
| GR-L3     | 100   | 100   | 100   | 50    | 0     | 0     | 0  | 0       |
| GR-L4     | 100   | 100   | 100   | 100   | 50    | 0     | 0  | 0       |
| GR-L5     | 100   | 100   | 100   | 100   | 100   | 50    | 0  | 0       |
| SS        | 100   | 100   | 100   | 100   | 100   | 100   | 50 | 8       |
| TS-full   | 100   | 100   | 100   | 100   | 100   | 100   | 92 | 50      |

### directness

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --------- | ----- | ----- | ----- | ----- | ----- | ----- | -- | ------- |
| GR-L0     | 50    | 0     | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L1     | 100   | 50    | 0     | 0     | 0     | 0     | 0  | 0       |
| GR-L2     | 100   | 100   | 50    | 0     | 0     | 0     | 0  | 0       |
| GR-L3     | 100   | 100   | 100   | 50    | 0     | 0     | 0  | 0       |
| GR-L4     | 100   | 100   | 100   | 100   | 50    | 0     | 0  | 0       |
| GR-L5     | 100   | 100   | 100   | 100   | 100   | 50    | 0  | 0       |
| SS        | 100   | 100   | 100   | 100   | 100   | 100   | 50 | 2       |
| TS-full   | 100   | 100   | 100   | 100   | 100   | 100   | 98 | 50      |


## 5. Experiment 2: Claim 기반 검증

원논문 Experiment 2와 같이 각 답변에서 factual claim을 추출하고, 평균 claim 수를 comprehensiveness proxy로, claim cluster 수를 diversity proxy로 사용했다.

| condition | avg_claims | avg_clusters_t05 | avg_clusters_t06 | avg_clusters_t07 | avg_clusters_t08 |
| --------- | ---------- | ---------------- | ---------------- | ---------------- | ---------------- |
| GR-L0     | 21         | 19.6             | 17.8             | 15.4             | 11.8             |
| GR-L1     | 19.4       | 18.4             | 16.2             | 13.8             | 10.6             |
| GR-L2     | 17.4       | 16.6             | 15.8             | 13.8             | 10.4             |
| GR-L3     | 20.2       | 18.6             | 16.2             | 14.2             | 10               |
| GR-L4     | 19.4       | 18.2             | 16.6             | 13.8             | 9.8              |
| GR-L5     | 24.2       | 22.6             | 20.4             | 17               | 11.4             |
| SS        | 19.2       | 18               | 15.2             | 13.4             | 9.4              |
| TS-full   | 21.4       | 20.2             | 19.2             | 17.4             | 13.2             |

## 6. 답변 생성 요약

| question_id | condition | map_batches | relevant_batches | reduce_partials |
| ----------- | --------- | ----------- | ---------------- | --------------- |
| Q1          | GR-L0     | 1           | 1                | 1               |
| Q1          | GR-L1     | 7           | 4                | 4               |
| Q1          | GR-L2     | 30          | 18               | 18              |
| Q1          | GR-L3     | 41          | 28               | 28              |
| Q1          | GR-L4     | 42          | 35               | 35              |
| Q1          | GR-L5     | 42          | 31               | 31              |
| Q1          | SS        | 0           | 0                | 0               |
| Q1          | TS-full   | 630         | 306              | 47              |
| Q2          | GR-L0     | 1           | 1                | 1               |
| Q2          | GR-L1     | 7           | 6                | 6               |
| Q2          | GR-L2     | 30          | 29               | 29              |
| Q2          | GR-L3     | 41          | 38               | 38              |
| Q2          | GR-L4     | 42          | 35               | 35              |
| Q2          | GR-L5     | 42          | 38               | 38              |
| Q2          | SS        | 0           | 0                | 0               |
| Q2          | TS-full   | 630         | 0                | 0               |
| Q3          | GR-L0     | 1           | 0                | 0               |
| Q3          | GR-L1     | 7           | 4                | 4               |
| Q3          | GR-L2     | 30          | 6                | 6               |
| Q3          | GR-L3     | 41          | 4                | 4               |
| Q3          | GR-L4     | 42          | 17               | 17              |
| Q3          | GR-L5     | 42          | 13               | 13              |
| Q3          | SS        | 0           | 0                | 0               |
| Q3          | TS-full   | 630         | 72               | 48              |
| Q4          | GR-L0     | 1           | 1                | 1               |
| Q4          | GR-L1     | 7           | 7                | 7               |
| Q4          | GR-L2     | 30          | 25               | 25              |
| Q4          | GR-L3     | 41          | 33               | 33              |
| Q4          | GR-L4     | 42          | 42               | 42              |
| Q4          | GR-L5     | 42          | 40               | 40              |
| Q4          | SS        | 0           | 0                | 0               |
| Q4          | TS-full   | 630         | 231              | 44              |
| Q5          | GR-L0     | 1           | 0                | 0               |
| Q5          | GR-L1     | 7           | 4                | 4               |
| Q5          | GR-L2     | 30          | 14               | 14              |
| Q5          | GR-L3     | 41          | 22               | 22              |
| Q5          | GR-L4     | 42          | 22               | 22              |
| Q5          | GR-L5     | 42          | 20               | 20              |
| Q5          | SS        | 0           | 0                | 0               |
| Q5          | TS-full   | 630         | 55               | 49              |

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
