# Sherlock Holmes Complete Collection GraphRAG 분석 보고서

작성일: 2026-04-23  
분석 위치: `workspace/`  
분석 도구: Microsoft GraphRAG, OpenRouter API

## 1. 요약

본 보고서는 Sir Arthur Conan Doyle의 Sherlock Holmes Complete Collection 텍스트 60개를 GraphRAG로 색인하고, 문서에서 추출된 엔티티, 관계, 커뮤니티 구조를 분석한 결과를 정리한 것이다. 데이터는 4개 장편과 56개 단편으로 구성된 공개 도메인 텍스트이며, GraphRAG는 이를 텍스트 유닛으로 분할한 뒤 엔티티와 관계를 추출하고 계층형 커뮤니티를 생성했다.

분석 결과, 전체 컬렉션의 지식 그래프는 Sherlock Holmes와 Watson을 중심으로 강하게 집중되어 있으며, London, Baker Street, Scotland Yard 같은 반복 배경과 수사 기관이 주요 허브로 나타났다. 개별 작품 단위에서는 Baskerville, Vermissa, Jefferson Hope, Sholto/Agra Treasure, Norwood, Scotland Yard 수사망 등 사건별 하위 커뮤니티가 형성되었다.

## 2. 데이터셋 설명

데이터셋 이름은 Sherlock Holmes Complete Collection이다. 총 60개의 `.txt` 파일로 구성되어 있으며, 사용자가 `workspace/input/` 폴더에 넣은 원문 파일을 GraphRAG의 입력으로 사용했다.

데이터셋의 주요 특징은 다음과 같다.

- 저자: Sir Arthur Conan Doyle
- 구성: Sherlock Holmes 장편 4개, 단편 56개
- 형식: 정제된 plain text 파일
- 라이선스 성격: 공개 도메인 텍스트
- 활용 목적: 문학 분석, NLP, 텍스트 기반 기계학습, 지식 그래프 분석

대표 입력 문서는 다음과 같다.

- `A Study In Scarlet.txt`
- `The Sign of the Four.txt`
- `The Hound of the Baskervilles.txt`
- `The Valley of Fear.txt`
- `A Scandal in Bohemia.txt`
- `The Adventure of the Speckled Band.txt`
- `The Red-Headed League.txt`

## 3. GraphRAG 처리 과정

GraphRAG 색인은 다음 흐름으로 실행되었다.

1. `load_input_documents`: `workspace/input/`의 60개 텍스트 문서 로드
2. `create_base_text_units`: 긴 문서를 분석 가능한 텍스트 유닛으로 분할
3. `create_final_documents`: 문서 메타데이터와 텍스트 유닛 연결
4. `extract_graph`: LLM을 사용해 엔티티와 관계 추출
5. `finalize_graph`: 그래프 정리 및 최종 엔티티/관계 테이블 생성
6. `create_communities`: 그래프 기반 계층형 커뮤니티 생성
7. `create_community_reports`: 각 커뮤니티에 대한 요약 보고서 생성
8. `generate_text_embeddings`: 엔티티, 텍스트 유닛, 커뮤니티 보고서 임베딩 생성

사용한 모델 설정은 다음과 같다.

- Chat/completion model: `openai/gpt-4o-mini` via OpenRouter
- Embedding model: `openai/text-embedding-3-small` via OpenRouter
- API key 저장 위치: `workspace/.env`
- 실제 API 키는 보안상 보고서와 git 커밋에 포함하지 않는다.

전체 인덱싱 런타임은 약 1,408.7초, 즉 약 23.5분이었다. 가장 오래 걸린 단계는 `extract_graph` 약 724.2초, `create_community_reports` 약 528.1초, `generate_text_embeddings` 약 146.5초였다.

## 4. 산출 테이블 개요

GraphRAG 실행 후 `workspace/output/`에 생성된 주요 parquet 산출물은 다음과 같다.

| 산출물 | 행 수 | 의미 |
| --- | ---: | --- |
| `documents.parquet` | 60 | 입력 문서 단위 |
| `text_units.parquet` | 856 | 분석용 텍스트 청크 |
| `entities.parquet` | 3,523 | 추출된 엔티티 |
| `relationships.parquet` | 6,059 | 엔티티 간 관계 |
| `communities.parquet` | 728 | 계층형 커뮤니티 |
| `community_reports.parquet` | 728 | 커뮤니티 요약 보고서 |

텍스트 유닛 기준 전체 토큰 수는 약 994,432개였다. 텍스트 유닛 하나의 평균 길이는 약 1,162토큰이고, 중앙값은 1,200토큰이다.

## 5. 문서 길이 분석

문서별 토큰 수를 비교하면 장편 소설 4개가 전체 데이터에서 가장 큰 비중을 차지한다. 가장 긴 문서는 `The Hound of the Baskervilles.txt`와 `The Valley of Fear.txt`였으며, 두 문서 모두 약 8만 개 이상의 토큰으로 분석되었다.

| 순위 | 문서 | 텍스트 유닛 수 | 토큰 수 |
| ---: | --- | ---: | ---: |
| 1 | `The Hound of the Baskervilles.txt` | 74 | 88,745 |
| 2 | `The Valley of Fear.txt` | 74 | 87,935 |
| 3 | `A Study In Scarlet.txt` | 56 | 66,242 |
| 4 | `The Sign of the Four.txt` | 55 | 65,912 |
| 5 | `The Naval Treaty.txt` | 16 | 18,922 |
| 6 | `The Priory School.txt` | 15 | 17,552 |

전체 문서의 중앙값은 문서당 11개 텍스트 유닛, 약 12,234토큰이다. 이는 대부분의 단편이 비교적 짧고, 장편 4개가 전체 분량의 큰 부분을 차지한다는 것을 보여준다.

## 6. 엔티티 분석

GraphRAG는 총 3,523개의 엔티티를 추출했다. 엔티티 타입은 PERSON, GEO, EVENT, ORGANIZATION이 대부분을 차지했다.

| 엔티티 타입 | 개수 |
| --- | ---: |
| PERSON | 1,348 |
| GEO | 942 |
| EVENT | 825 |
| ORGANIZATION | 400 |
| 기타/오탈자 타입 | 8 |

엔티티 빈도의 중앙값은 1이고 평균은 약 2.03이다. 즉 대부분의 엔티티는 한두 번만 등장하지만, Sherlock Holmes, Holmes, Watson처럼 반복 등장하는 핵심 엔티티가 그래프의 중심성을 크게 끌어올린다.

관계 가중치 기준 상위 엔티티는 다음과 같다.

| 순위 | 엔티티 | 관계 가중치 합 | 연결 수 |
| ---: | --- | ---: | ---: |
| 1 | SHERLOCK HOLMES | 5,494 | 574 |
| 2 | HOLMES | 5,228 | 603 |
| 3 | WATSON | 2,131 | 167 |
| 4 | SIR HENRY | 611 | 57 |
| 5 | LONDON | 567 | 87 |
| 6 | DR. WATSON | 565 | 52 |
| 7 | MCMURDO | 526 | 65 |
| 8 | LESTRADE | 509 | 47 |
| 9 | SCOTLAND YARD | 494 | 53 |
| 10 | DOUGLAS | 435 | 59 |

주의할 점은 `SHERLOCK HOLMES`, `HOLMES`, `MR. HOLMES`처럼 같은 인물이 여러 표기 형태로 분리되어 있다는 것이다. 이는 GraphRAG의 기본 엔티티 추출 결과에서 흔히 발생하는 정규화 이슈이며, 후속 분석에서 동일 인물 병합을 수행하면 중심성 결과가 더 정확해질 수 있다.

## 7. 관계 분석

총 6,059개의 관계가 추출되었고, 관계 가중치 합은 38,605였다. 관계 가중치의 중앙값은 6, 평균은 약 6.37, 최대값은 450이었다.

가장 강한 관계는 Holmes와 Watson의 관계였다. 이는 두 인물이 작품 전체의 핵심 서사 장치이자 탐정-기록자, 추론-해설, 행동-관찰의 구조를 담당하기 때문이다.

| 순위 | 관계 | 가중치 | 해석 |
| ---: | --- | ---: | --- |
| 1 | HOLMES - WATSON | 450 | 전체 시리즈의 중심 파트너십 |
| 2 | WATSON - HOLMES | 319 | 동일 관계가 방향/표기 차이로 반복 추출됨 |
| 3 | SHERLOCK HOLMES - WATSON | 276 | Holmes 표기 차이에 따른 핵심 관계 |
| 4 | WATSON - SHERLOCK HOLMES | 238 | Watson 중심 서술 구조 반영 |
| 5 | ARTHUR CONAN DOYLE - SHERLOCK HOLMES | 214 | 저자와 창작 인물의 메타 관계 |
| 6 | SHERLOCK HOLMES - BAKER STREET | 203 | 주요 거점인 Baker Street의 중심성 |

관계망은 인물 중심으로 강하게 구성되지만, London, Baker Street, Scotland Yard 같은 장소와 조직도 매우 높은 연결성을 보인다. 이는 Sherlock Holmes 서사가 사건 현장, 도시 공간, 수사 기관과 반복적으로 결합되어 있음을 보여준다.

## 8. 커뮤니티 구조 분석

GraphRAG는 총 728개의 커뮤니티를 생성했다. 레벨별 커뮤니티 수와 크기는 다음과 같다.

| 레벨 | 커뮤니티 수 | 최소 크기 | 중앙값 | 평균 크기 | 최대 크기 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 40 | 2 | 61.0 | 74.25 | 371 |
| 1 | 256 | 2 | 8.0 | 11.50 | 220 |
| 2 | 367 | 2 | 4.0 | 6.06 | 175 |
| 3 | 58 | 2 | 3.0 | 10.17 | 165 |
| 4 | 5 | 2 | 2.0 | 61.60 | 161 |
| 5 | 2 | 2 | 70.5 | 70.50 | 139 |

본 보고서에서는 사용자가 요청한 Level 1부터 Level 4까지를 중심으로 해석한다.

### Level 1

Level 1은 256개의 커뮤니티로 구성되어 있으며, 주요 사건과 작품군이 비교적 넓은 단위로 묶인다. 가장 큰 커뮤니티는 `Sherlock Holmes and Dr. John Watson Community`로, 크기 220의 대형 커뮤니티이다. 이 레벨에서는 Holmes-Watson 중심 커뮤니티가 가장 강하고, Norwood, Scotland Yard, Baskerville, Vermissa, Sholto/Agra Treasure 같은 사건군이 분리되어 나타난다.

주요 Level 1 커뮤니티는 다음과 같다.

| 커뮤니티 | 크기 | 제목 |
| ---: | ---: | --- |
| 73 | 220 | Sherlock Holmes and Dr. John Watson Community |
| 40 | 177 | Sherlock Holmes and Dr. Watson Community |
| 43 | 48 | Norwood Community: Investigations Surrounding Jonas Oldacre and McFarlane |
| 44 | 37 | Scotland Yard Investigations Community |
| 221 | 34 | Princetown and Baskerville Mystery Community |
| 197 | 30 | Vermissa Criminal Underworld: McMurdo and Lodge Dynamics |

### Level 2

Level 2는 367개 커뮤니티로 더 잘게 분해된다. Holmes의 수사 네트워크가 여전히 가장 크지만, Baskerville Hall, Jefferson Hope, McMurdo, John Ferrier 등 작품별 중심 인물이 더 선명하게 드러난다.

| 커뮤니티 | 크기 | 제목 |
| ---: | ---: | --- |
| 335 | 175 | Sherlock Holmes Investigative Community |
| 298 | 151 | Sherlock Holmes' Investigative Community |
| 334 | 43 | Sherlock Holmes and the Detective Network |
| 487 | 19 | Jefferson Hope and the Nevada Mountains |
| 521 | 19 | McMurdo and the Criminal Underworld of Vermissa |
| 556 | 17 | The Baskerville Mystery Community |
| 560 | 17 | Baskerville Hall and the Legend of Sir Charles |

### Level 3

Level 3은 58개 커뮤니티로, 일부 대형 Holmes 중심 커뮤니티와 사건별 세부 커뮤니티가 함께 나타난다. `Merripit House and the Stapleton Family Mystery`, `Von Bork and Espionage Network`, `Wisteria Lodge and the Oxshott Mystery`처럼 작품 내부의 세부 장소와 사건망이 강조된다.

| 커뮤니티 | 크기 | 제목 |
| ---: | ---: | --- |
| 689 | 165 | Sherlock Holmes Community and His Investigations |
| 669 | 143 | Sherlock Holmes Investigation Community |
| 683 | 38 | Sherlock Holmes and Dr. John Watson Community |
| 702 | 13 | Merripit House and the Stapleton Family Mystery |
| 696 | 11 | Von Bork and Espionage Network |
| 715 | 11 | Wisteria Lodge and the Oxshott Mystery |

### Level 4

Level 4는 5개 커뮤니티만 생성되었다. 이 레벨에서는 대부분 Holmes 중심 커뮤니티로 다시 압축되며, 일부 매우 작은 사건 단위가 별도 커뮤니티로 남는다.

| 커뮤니티 | 크기 | 제목 |
| ---: | ---: | --- |
| 723 | 161 | Sherlock Holmes Investigative Community |
| 721 | 141 | Sherlock Holmes Investigative Community |
| 722 | 2 | The Roylotts of Stoke Moran and Sherlock Holmes Investigation |
| 724 | 2 | Dancing Men and the Tool-House Mystery |
| 725 | 2 | Reading and Criminal Gang Dynamics |

## 9. 네트워크 지도 시각화

요청에 따라 Level 1부터 Level 4까지 각각 하나의 네트워크 지도를 생성했다. 각 지도에서 노드 하나는 해당 레벨의 커뮤니티 하나를 의미하고, 노드 크기는 커뮤니티에 포함된 엔티티 수를 반영한다. 엣지는 서로 다른 커뮤니티 사이의 관계 가중치를 합산한 값이며, 선이 두꺼울수록 커뮤니티 간 연결 강도가 높다.

| 레벨 | 노드 수 | 엣지 수 | 최대 커뮤니티 크기 | 중앙값 크기 | 이미지 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 256 | 1,143 | 220 | 8.0 | [PNG](../level_network_maps/community_level_1_network_map.png), [SVG](../level_network_maps/community_level_1_network_map.svg) |
| 2 | 367 | 1,446 | 175 | 4.0 | [PNG](../level_network_maps/community_level_2_network_map.png), [SVG](../level_network_maps/community_level_2_network_map.svg) |
| 3 | 58 | 148 | 165 | 3.0 | [PNG](../level_network_maps/community_level_3_network_map.png), [SVG](../level_network_maps/community_level_3_network_map.svg) |
| 4 | 5 | 5 | 161 | 2.0 | [PNG](../level_network_maps/community_level_4_network_map.png), [SVG](../level_network_maps/community_level_4_network_map.svg) |

전체 갤러리는 [`../level_network_maps/index.html`](../level_network_maps/index.html)에서 확인할 수 있다.

### Level 1 네트워크 지도

![Level 1 community network map](../level_network_maps/community_level_1_network_map.png)

Level 1 지도는 가장 복잡하고 균형 잡힌 구조를 보인다. 중심부에는 Holmes-Watson 관련 대형 커뮤니티가 위치하고, 주변부에는 개별 사건 또는 특정 작품의 독립적인 클러스터가 퍼져 있다. 이는 전체 컬렉션이 반복 주인공을 공유하면서도 각 사건별 독립성이 강하다는 점을 보여준다.

### Level 2 네트워크 지도

![Level 2 community network map](../level_network_maps/community_level_2_network_map.png)

Level 2 지도는 Level 1보다 노드 수가 많고 세분화되어 있다. 핵심 Holmes 수사망은 유지되지만, Baskerville, Vermissa, Jefferson Hope, John Ferrier 등 장편 소설의 서사 축이 더 뚜렷하게 분리된다.

### Level 3 네트워크 지도

![Level 3 community network map](../level_network_maps/community_level_3_network_map.png)

Level 3은 노드 수가 줄어드는 대신, 대형 Holmes 중심 커뮤니티와 소수의 사건별 커뮤니티가 함께 나타난다. 이 단계에서는 특정 장소, 인물 관계, 사건 장치가 강조되어 문학적 서브플롯 분석에 유용하다.

### Level 4 네트워크 지도

![Level 4 community network map](../level_network_maps/community_level_4_network_map.png)

Level 4는 5개 커뮤니티만 남기 때문에 전체 구조가 매우 압축적으로 표현된다. 두 개의 대형 Holmes 수사 커뮤니티와 세 개의 소규모 사건 커뮤니티가 분리되어 있으며, 전체 데이터의 상위 추상화 결과로 볼 수 있다.

## 10. 주요 해석

첫째, Sherlock Holmes Complete Collection의 그래프 구조는 압도적으로 Holmes와 Watson을 중심으로 형성된다. 이는 두 인물이 거의 모든 작품의 서사적 연결고리 역할을 하며, 탐정과 기록자라는 관계가 전체 컬렉션의 핵심 축임을 보여준다.

둘째, 장소와 기관은 단순 배경이 아니라 관계망의 중요한 허브로 작동한다. London, Baker Street, Scotland Yard는 많은 사건과 인물을 연결하는 반복 노드이며, Holmes 세계관의 공간적·제도적 중심을 형성한다.

셋째, 장편 소설의 영향력이 크다. `The Hound of the Baskervilles`, `The Valley of Fear`, `A Study In Scarlet`, `The Sign of the Four`는 텍스트 분량도 크고, Baskerville, Vermissa, Jefferson Hope, Sholto/Agra Treasure 같은 독립적인 대형 사건 커뮤니티를 만든다.

넷째, 엔티티 정규화가 후속 과제로 필요하다. `SHERLOCK HOLMES`, `HOLMES`, `MR. HOLMES`, `DR. WATSON`, `WATSON`처럼 같은 대상을 가리키는 표기가 분리되어 있어, 중심성 분석이나 빈도 분석을 더 정밀하게 하려면 별도 병합 규칙이 필요하다.

다섯째, 커뮤니티 레벨별 분석은 서로 다른 해상도의 문학 분석을 가능하게 한다. Level 1은 큰 사건군과 반복 인물 구조를 보기 좋고, Level 2는 작품별 사건망을 파악하기 좋으며, Level 3은 세부 장소와 서브플롯 해석에 유용하다. Level 4는 상위 추상화 관점에서 전체 구조를 간단히 요약하는 데 적합하다.

## 11. 한계와 개선 방향

이번 분석은 GraphRAG의 자동 엔티티 추출과 LLM 기반 커뮤니티 요약에 의존한다. 따라서 엔티티 표기 중복, 타입 오분류, 관계 방향성 중복, 작품 외부 메타 관계의 혼입 가능성이 있다.

후속 개선 방향은 다음과 같다.

- Holmes, Sherlock Holmes, Mr. Holmes 등 동일 인물 표기를 병합하는 엔티티 정규화
- Watson, Dr. Watson, John Watson 표기 병합
- PERSON, GEO, EVENT, ORGANIZATION 외의 오탈자 타입 정리
- 작품별 그래프와 전체 그래프를 분리해 비교
- 중심성 지표, 커뮤니티 modularity, bridge node 분석 추가
- 특정 질문에 대한 GraphRAG query 결과를 보고서에 추가

## 12. 산출물 위치

주요 산출물은 다음 위치에 저장되어 있다.

- 보고서: `workspace/reports/sherlock_holmes_graphrag_report.md`
- Level별 네트워크 지도 갤러리: `workspace/level_network_maps/index.html`
- Level 1 PNG: `workspace/level_network_maps/community_level_1_network_map.png`
- Level 2 PNG: `workspace/level_network_maps/community_level_2_network_map.png`
- Level 3 PNG: `workspace/level_network_maps/community_level_3_network_map.png`
- Level 4 PNG: `workspace/level_network_maps/community_level_4_network_map.png`
- 네트워크 지도 생성 스크립트: `workspace/export_level_network_maps.py`

## 13. 결론

Sherlock Holmes Complete Collection은 GraphRAG 분석에 적합한 문학 텍스트 데이터셋이다. 전체 그래프는 Holmes-Watson 파트너십을 중심으로 강하게 응집되어 있으며, 장편 소설과 주요 단편에서 파생된 사건별 커뮤니티가 주변 구조를 형성한다. GraphRAG를 통해 단순 키워드 분석보다 풍부한 인물-장소-사건 관계망을 추출할 수 있었고, 커뮤니티 레벨별 네트워크 지도는 컬렉션의 서사 구조를 다양한 해상도로 관찰하는 데 유용했다.
