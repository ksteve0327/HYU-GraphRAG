# AI 시스템 반도체 특허 GraphRAG v3 통합 보고서

HTML 보고서: `/Users/dabeenkim/Documents/GitHub/HYU-Graphrag/workspace_patent_v3/reports/graphrag_main_report.html`

## 0. 결론 요약

- `workspace_patent_v3`는 v2의 전처리 개선 방향을 유지하되, GraphRAG 설정을 L0/L1 community report 생성이 가능하도록 조정해 재실험한 결과이다.
- GraphRAG indexing 결과는 community `8,167개`, community report `8,166개`이며 누락은 `L3 community 7940`이다.
- EXP 1/2는 GraphRAG 논문의 평가 흐름을 5문항 pilot으로 축소해 적용했다. 조건은 `GR-L0/L1/L2/L3/L4/L5`, `SS`, `TS-full` 8개이다.
- 최종 EXP 실행은 답변 `40/40`, judge `100/100`, claim extraction `40/40`을 완료했다.
- EXP 로그 기준 토큰은 input `47,473,263`, output `513,016`, 추정 비용 `$7.4309`이다.
- 네트워크 시각화는 `/Users/dabeenkim/Documents/GitHub/HYU-Graphrag/workspace_patent_v3/report_visualizations/graphrag_v3_network_dashboard.html`에 별도 인터랙티브 대시보드로 생성했고, 본 보고서에 iframe으로 삽입했다.
- 이번 pilot에서는 TS-full과 SS가 다수의 judge 비교에서 강하게 선택되었다. 이는 GraphRAG가 항상 우수하다는 결론이 아니라, 현재 특허 데이터/프롬프트/5문항 조건에서 full-source 요약과 semantic search가 더 구체적인 근거를 많이 제공했다는 신호로 해석해야 한다.

## 1. v3 데이터 전처리 및 입력 구조

v3 입력은 특허 원문을 그대로 넣는 방식이 아니라, 특허 식별자, 기술 분류명, IPC/CPC 설명, 정규화 출원인/권리자, 목적/솔루션 요약, 대표청구항을 하나의 `graphrag_text`로 결합한 구조이다. 이 방식은 코드형 분류값과 다국어 출원인 alias가 GraphRAG entity로 분산되는 문제를 줄이기 위한 것이다.

| 항목 | 값 | 해석 |
| --- | --- | --- |
| 특허 문서 | 6,645 | 전처리 후 GraphRAG 입력 CSV의 row 수 |
| 입력 컬럼 | 54 | 특허 식별자, 분류, IPC/CPC, 출원인, 요약/청구항 등 |
| GraphRAG documents | 6,645 | GraphRAG 문서 테이블 |
| Text units | 8,341 | 1,200 token chunk, 100 token overlap |
| Text unit tokens | 7,350,105 | 평균 881.2 tokens/chunk |
| Entities | 38,344 | LLM 추출 entity |
| Relationships | 70,425 | LLM 추출 relationship |
| Communities | 8,167 | 계층 커뮤니티 전체 |
| Community reports | 8,166 | 생성 완료된 community report |

### 1.1 사용 컬럼과 사용 이유

| 컬럼 | 역할 | 사용 이유 |
| --- | --- | --- |
| patent_id, 출원번호, 공개번호, 등록번호 | 식별/추적 | 문헌 단위 추적과 source reference의 기준 |
| 발명의 명칭, 요약, 대표청구항 | 기술 내용 | 기술 문제, 장치/방법, 핵심 청구항을 entity/relationship 추출에 제공 |
| AI요약(목적), AI요약(솔루션), AI요약(목적+솔루션) | 문제-해결 구조 | 특허 도메인의 purpose/solution 관계를 강화 |
| 중분류, 중분류명, 소분류, 소분류명 | 특허 분류 | AA/AAD 같은 코드가 의미 없이 분리되지 않도록 설명명을 함께 입력 |
| 메인 IPC, 메인 IPC 설명, 전체 IPC, 전체 IPC 설명 | 기술 분류 | G06N-003/08 같은 IPC 코드의 의미를 patent_class entity에 반영 |
| 메인 CPC, 전체 CPC | 보조 분류 | IPC와 함께 기술 영역의 cross-category 연결을 보강 |
| 출원인정리, 출원인정규화, 현재권리자정리, 현재권리자정규화 | 권리자 정규화 | Samsung Electronics/삼성전자 같은 alias 분리를 줄임 |
| 국가코드, 출원인 국적, 현재권리자 국적 | 지역/국적 | 출원 전략과 지역 분포 해석에 사용 |
| 출원일, 출원연도, 공개일, 등록일, 법적상태 | 시간/상태 | 기술 변화와 권리 상태 분석에 사용 |
| graphrag_text | 최종 입력 텍스트 | 위 컬럼을 특허ID, 기술 도메인, 분류명, IPC 설명, 출원인 정규화, 목적/솔루션, 요약, 대표청구항 순서로 결합 |

## 2. GraphRAG 설정과 추출 기준

| 구분 | v3 기준 |
| --- | --- |
| LLM | `openai/gpt-4o-mini` via OpenRouter, `max_tokens=2048`, `concurrent_requests=8` |
| Embedding | `openai/text-embedding-3-small` |
| Input | `input/patent_graphrag_input_v3.csv`, `text_column=graphrag_text`, `encoding=utf-8-sig` |
| Chunking | `size=1200`, `overlap=100`, `encoding_model=o200k_base` |
| Entity types | `organization`, `person`, `geo`, `technology`, `component`, `process`, `material`, `application`, `patent_class`, `product` |
| Community report | `max_input_length=5000`, `max_length=1200` |
| Cluster graph | `max_cluster_size=10` |

### 2.1 Entity 기준

- 조직/인물/지역 중심 기본 GraphRAG 타입에서 벗어나 특허 도메인 타입을 추가했다. 핵심 타입은 `technology`, `component`, `process`, `material`, `application`, `patent_class`, `product`이다.
- 기술어, 장치, 방법, IPC/CPC/중분류/소분류 코드는 `organization`, `person`, `geo`, `event`로 분류하지 않도록 프롬프트에 명시했다.
- `출원인정규화`, `현재권리자정규화`를 우선 사용해 Samsung Electronics/삼성전자처럼 alias가 분리되는 문제를 줄였다.
- `AA`, `AAD`, `G06N-003/08` 같은 코드형 entity는 설명명을 함께 넣어 `patent_class`의 의미가 약해지지 않도록 했다.

### 2.2 Relationship 기준

- 관계는 단순 동시출현이 아니라 특허 의미를 설명해야 한다. 예: 조직이 기술을 개발/보유/출원, 기술이 구성요소를 사용/개선/가속, 분류코드가 기술/응용을 포괄, 구성요소가 프로세스나 응용을 가능하게 하는 관계.
- 관계 강도는 1-10 점수로 추출하며, GraphRAG 내부에서는 중복 관계와 weight가 네트워크 중심성에 반영된다.
- 너무 일반적인 `DEVICE`, `METHOD`, `SYSTEM`, `DATA`는 구체 기술구와 결합되지 않으면 제외하도록 했다.

### 2.3 Community 기준

- GraphRAG는 entity/relationship graph를 계층적 community로 분할하고, 각 level별 community report를 생성한다.
- v3의 성공 기준은 `L0-L5` community report가 존재하는지였고, 실제로 L0/L1은 완성되었다. 단, L3에서 community 7940 report 1개가 누락되었다.
- community report는 제목, 요약, 중요도 rating, 상세 findings를 포함하며, EXP 1의 GR-L0-L5 조건은 이 report level을 query-time context로 사용한다.

## 3. GraphRAG indexing 결과

### 3.1 Community report 완성도

| Level | Communities | Reports | Missing | Completeness |
| --- | --- | --- | --- | --- |
| L0 | 74 | 74 | 0 | 100.00% |
| L1 | 1,250 | 1,250 | 0 | 100.00% |
| L2 | 4,553 | 4,553 | 0 | 100.00% |
| L3 | 2,066 | 2,065 | 1 | 99.95% |
| L4 | 201 | 201 | 0 | 100.00% |
| L5 | 19 | 19 | 0 | 100.00% |
| L6 | 2 | 2 | 0 | 100.00% |
| L7 | 2 | 2 | 0 | 100.00% |

### 3.2 Entity type 분포

| Entity type | Count |
| --- | --- |
| COMPONENT | 15,971 |
| PROCESS | 8,731 |
| TECHNOLOGY | 3,525 |
| PATENT_CLASS | 3,240 |
| ORGANIZATION | 1,903 |
| PRODUCT | 1,838 |
| APPLICATION | 1,825 |
| MATERIAL | 726 |
| PERSON | 268 |
| GEO | 225 |
| DATA | 61 |
| PROJECT | 12 |
| IPC | 4 |
| SIGNAL | 3 |
| VARIABLES | 2 |
| PARAMETER | 2 |
| DATABASE | 1 |
| PROBLEM | 1 |
| DATA STRUCTURE | 1 |
| CPC | 1 |
| RESEARCH_PROJECT | 1 |
| GEOMETRY | 1 |
| SYSTEM | 1 |
| SOFTWARE | 1 |

### 3.3 Top entities

| Entity | Type | Frequency | Degree | Description |
| --- | --- | --- | --- | --- |
| NEURAL NETWORK | TECHNOLOGY | 673 | 1,244 | Neural networks represent a foundational technology in advanced computational systems, significantly enhancing fields s… |
| G06N-003/08 | PATENT_CLASS | 1,558 | 1,033 | The entity "G06N-003/08" refers to a comprehensive classification within the International Patent Classification (IPC) … |
| SEMICONDUCTOR DEVICE | TECHNOLOGY | 2 | 928 | The "semiconductor device" represents a broad technology category within the field of electronics. This category includ… |
| PROCESSOR | PRODUCT | 33 | 823 | The processor, as described in the associated patent, is an advanced computational device engineered to enhance perform… |
| G06N-003/063 | PATENT_CLASS | 1,193 | 701 | The IPC classification code G06N-003/063 pertains to the hardware or physical implementation of neural networks, reflec… |
| G06N-003/04 | PATENT_CLASS | 986 | 628 | G06N-003/04 is a significant classification within the realm of neural network architecture and topology, essential for… |
| US | GEO | 1,612 | 500 | The United States (US) serves as a pivotal jurisdiction in the realm of intellectual property, particularly in the area… |
| ELECTRONIC DEVICE | PRODUCT | 165 | 490 | The "ELECTRONIC DEVICE" encompasses a wide array of functionalities and technologies designed for advanced computing an… |
| MEMORY DEVICE | PRODUCT | 95 | 465 | The MEMORY DEVICE is a sophisticated semiconductor product designed to optimize data storage and processing through adv… |
| AAD | PATENT_CLASS | 769 | 453 | AAD is a specific subcategory that focuses on neural network accelerators, representing a crucial segment within the br… |
| CONVOLUTIONAL NEURAL NETWORK | TECHNOLOGY | 202 | 412 | The Convolutional Neural Network (CNN) is a pivotal deep learning technology extensively detailed in the patent, primar… |
| MEMORY | COMPONENT | 381 | 396 | **Comprehensive Summary on MEMORY:**<br><br>Memory is a crucial component in advanced processing systems, integral to the per… |
| NEURAL NETWORK MODEL | COMPONENT | 38 | 363 | The "Neural Network Model" is a sophisticated pre-stored computational structure integral to various advanced learning … |
| SAMSUNG ELECTRONICS | ORGANIZATION | 724 | 361 | Samsung Electronics is a leading technology company based in South Korea, recognized for its substantial contributions … |
| PROCESSING ELEMENT | COMPONENT | 192 | 355 | The "Processing Element" (PE) is a vital hardware component that operates within various architectures including Neural… |

### 3.4 Top relationships

| Source | Target | Weight | Combined degree | Description |
| --- | --- | --- | --- | --- |
| SAMSUNG ELECTRONICS | ELECTRONIC DEVICE | 526 | 851 | Samsung Electronics is a leading technology company that has developed and holds numerous patents related to electronic devices t… |
| G06N-003/08 | NEURAL NETWORK | 458 | 2,277 | The classification G06N-003/08 encompasses a comprehensive array of neural network learning methods utilized in various technolog… |
| G06N-003/04 | NEURAL NETWORK | 429 | 1,872 | The patent classification G06N-003/04 is specifically associated with the architecture and topology of neural networks. It encomp… |
| SAMSUNG ELECTRONICS | MEMORY DEVICE | 424 | 826 | Samsung Electronics is the applicant and current rights holder for a range of patents related to advanced memory device technolog… |
| SAMSUNG ELECTRONICS | SEMICONDUCTOR PACKAGE | 385 | 579 | Samsung Electronics is the applicant and current rights holder for multiple patents related to a semiconductor package that inclu… |
| REBELLIONS | NEURAL PROCESSING DEVICE | 376 | 182 | Rebellions is the applicant and current rights holder of multiple patents pertaining to a neural processing device. These patents… |
| ELECTRONIC DEVICE | PROCESSOR | 344 | 1,313 | The electronic device is a sophisticated system that incorporates a highly specialized processor, designed to manage a wide range… |
| DEEPX | NEURAL PROCESSING UNIT | 335 | 313 | DEEPX is a prominent organization that serves as the applicant and current rights holder for multiple patents related to the Neur… |
| SK HYNIX | PROCESSING-IN-MEMORY DEVICE | 322 | 175 | SK Hynix is both the applicant and current rights holder for the patent concerning the processing-in-memory device. This technolo… |
| AAD | NEURAL NETWORK | 249 | 1,697 | The AAD classification system categorizes patents that pertain to innovations in neural networks and their accelerators, emphasiz… |
| MEMORY | PROCESSOR | 241 | 1,219 | Memory and Processor are two integral components working in tandem within computing systems, particularly in the context of artif… |
| RENESAS ELECTRONICS | SEMICONDUCTOR DEVICE | 240 | 940 | Renesas Electronics is the applicant and current rights holder of multiple patents pertaining to a semiconductor device. These pa… |
| MICRON TECHNOLOGY | MEMORY DEVICE | 236 | 562 | Micron Technology is a key player in the field of memory device innovation and holds numerous patents associated with various fun… |
| PROCESSOR | MEMORY | 223 | 1,219 | The integration of PROCESSOR and MEMORY is pivotal in the realm of computing architecture, especially in the context of advanced … |
| US | INTEL | 222 | 802 | Intel is a prominent technology company based in the United States, recognized for its innovations in various fields, including s… |

### 3.5 Top community reports

| Level | Community | Rank | Size | Title | Summary |
| --- | --- | --- | --- | --- | --- |
| L4 | 8062 | 9.5 | 339 | Key Semiconductor Entities: Renesas Electronics, Semiconductor Energy Laborator… | This community consists of prominent players in the semiconductor industry, namely Renesas Electronics, the Semiconductor Energy Laboratory, and ROHM… |
| L0 | 1 | 9 | 1,163 | Neural Processing Community and Associated Technologies | The community revolves around essential components integral to neural processing architectures, which include Processing Elements, Neural Processing … |
| L0 | 29 | 9 | 645 | IBM and Advanced Neural Network Technologies | This community is centered around IBM and its related technologies that enhance artificial intelligence and neural network processing, emphasizing va… |
| L0 | 10 | 9 | 392 | NVIDIA and Neural Network Innovations | The community consists of entities focused on advanced technologies in neural networks and AI applications, prominently featuring NVIDIA as a leading… |
| L1 | 584 | 9 | 196 | Advanced Semiconductor Device Components Community | This community revolves around key components of advanced semiconductor devices, specifically focusing on innovative structures such as ion controlla… |
| L2 | 2743 | 9 | 165 | Advanced Computing Community: Processor & Network Controller Suite | This community is centered around two key entities, the Processor and Network Controller, which are integral to advanced computational tasks focused … |
| L1 | 497 | 9 | 163 | AI-Enhanced Memory Technology Community | The community centers around cutting-edge technologies related to AI and memory systems, comprising entities such as AMD, High-Bandwidth Memory (HBM)… |
| L1 | 296 | 9 | 122 | Intel and AI Machine Learning Innovations | The community centered around Intel features several entities contributing to advancements in machine learning technology. Key players include variou… |
| L2 | 1365 | 9 | 81 | Neural Network Processing Community | This community is centered around key entities related to neural network processing, notably the Processing Element (PE) and its interactions with va… |
| L1 | 355 | 9 | 77 | NVIDIA's Advanced Neural Network Technologies | The community centers around NVIDIA and its innovative technological entities, focusing on advanced semiconductor technologies specifically designed … |
| L1 | 999 | 9 | 65 | Microsoft AI Semiconductor Innovations | The community is centered around Microsoft and its extensive portfolio of patents relating to artificial intelligence (AI) semiconductor technologies… |
| L1 | 287 | 9 | 63 | GPU-Powered Machine Learning Community | The community centers around advanced GPU technologies that enhance machine learning and data processing capabilities. Key entities, including the Gr… |

### 3.6 GraphRAG 네트워크 시각화

인터랙티브 네트워크 대시보드: `/Users/dabeenkim/Documents/GitHub/HYU-Graphrag/workspace_patent_v3/report_visualizations/graphrag_v3_network_dashboard.html`

<div class="dashboard-embed"><iframe src="../report_visualizations/graphrag_v3_network_dashboard.html" title="GraphRAG v3 Network Dashboard"></iframe></div>

| 시각화 | Nodes | Links | 해석 목적 |
| --- | --- | --- | --- |
| Core entity network | 95 | 230 | GraphRAG 전체 entity-relationship 중 degree/weight가 높은 핵심 허브 구조 |
| Organization-technology network | 110 | 220 | 출원인/권리자와 기술·제품·부품·공정 entity의 직접 연결 |
| IPC/CPC technology network | 95 | 180 | 순수 IPC/CPC 코드와 기술 entity의 연결 구조 |
| Technology-only internal network | 100 | 220 | 조직/분류를 제외한 기술·부품·공정·제품 내부 구조 |
| Applicant-only portfolio network | 38 | 160 | 공유 기술 포트폴리오 기반 출원인 간 유사 네트워크 |
| Community hierarchy network | 168 | 160 | L0-L2 parent-child community hierarchy |

### 3.7 네트워크 시각화 해석

- Core network는 GraphRAG가 추출한 전체 entity-relationship 중 중심성이 높은 구조를 보여준다. 현재 v3 core hub는 `NEURAL NETWORK, G06N-003/08, SEMICONDUCTOR DEVICE, PROCESSOR, G06N-003/063, G06N-003/04` 중심으로 형성된다.
- IPC/CPC network는 중분류/소분류 코드(AA, AAD 등)를 제외하고 순수 IPC/CPC와 기술 entity 연결만 표시한다. 핵심 분류 허브는 `NEURAL NETWORK, G06N-003/08, SEMICONDUCTOR DEVICE, PROCESSOR, G06N-003/063, G06N-003/04`로 나타난다.
- Organization-technology network는 출원인/권리자가 어떤 기술·제품·부품·공정 entity와 직접 연결되는지를 보여준다. 이 축은 출원인 중심 쏠림이 실제 기술 포트폴리오와 어떻게 연결되는지 확인하는 데 사용한다.
- Technology-only network는 조직과 특허분류를 제거한 뒤 기술·부품·공정·제품 entity 사이의 내부 구조를 보여준다. 기술 자체의 구성요소/방법/제품 연결을 보기 위한 view이다.
- Applicant-only portfolio network는 직접 공동출원이 아니라 공유 기술 entity 기반 유사도 네트워크이다. 따라서 경쟁사/기관이 같은 기술 묶음에 얼마나 함께 노출되는지를 보는 용도이다.
- Community hierarchy network는 L0-L2 parent-child 관계를 시각화한다. L0은 넓은 기술 주제, L1/L2는 더 세분화된 기술/조직/제품 묶음으로 해석한다.
- Bridge entity는 여러 L2 community를 연결하는 허브이다. 상위 bridge entity는 `G06N-003/08, NEURAL NETWORK, G06N-003/063, G06N-003/04, PROCESSOR, ELECTRONIC DEVICE`이며, 이들은 기술 분류와 실제 기술 entity 사이를 이어주는 해석상 핵심 노드다.

### 3.8 Bridge entities

| Rank | Entity | Type | Bridge score | Degree |
| --- | --- | --- | --- | --- |
| 1 | G06N-003/08 | PATENT_CLASS | 734 | 1,033 |
| 2 | NEURAL NETWORK | TECHNOLOGY | 682 | 1,244 |
| 3 | G06N-003/063 | PATENT_CLASS | 512 | 701 |
| 4 | G06N-003/04 | PATENT_CLASS | 483 | 628 |
| 5 | PROCESSOR | PRODUCT | 476 | 823 |
| 6 | ELECTRONIC DEVICE | PRODUCT | 299 | 490 |
| 7 | SEMICONDUCTOR DEVICE | TECHNOLOGY | 292 | 928 |
| 8 | MEMORY | COMPONENT | 276 | 396 |
| 9 | CONVOLUTIONAL NEURAL NETWORK | TECHNOLOGY | 262 | 412 |
| 10 | SAMSUNG ELECTRONICS | ORGANIZATION | 251 | 361 |
| 11 | NEURAL NETWORK MODEL | COMPONENT | 244 | 363 |
| 12 | MEMORY DEVICE | PRODUCT | 227 | 465 |

## 4. 논문식 Experiment 1/2 설계

GraphRAG 논문의 흐름을 그대로 따르되, 비용/시간 제약 때문에 125문항 전체가 아니라 5문항 pilot으로 축소했다. 질문 생성 모델은 `openai/gpt-4o`, 답변/Judge/Claim 모델은 `openai/gpt-4o-mini`를 사용했다.

| Question ID | Question |
| --- | --- |
| Q1 | How does the technology landscape of AI system semiconductors evolve over time, and what are the emerging trends across different technology categories and subcategories? |
| Q2 | What are the key semantic technology communities identified within the corpus, and how do they interact or overlap with each other in terms of shared entities and relationships? |
| Q3 | What strategies are applicants employing to position themselves within the AI system semiconductor patent landscape, and how do these strategies vary across different technology categories and IPC classifications? |
| Q4 | Where are the significant points of convergence between different technology categories and IPC classifications, and what does this reveal about cross-category innovation and collaboration? |
| Q5 | What are the identified bridge technologies or gaps within the AI system semiconductor domain, and how might these influence future research and development efforts? |

### 4.1 조건별 답변 생성 구조

| Condition | Questions | Avg map batches | Avg relevant batches | Avg reduce partials |
| --- | --- | --- | --- | --- |
| GR-L0 | 5 | 1 | 0.6 | 0.6 |
| GR-L1 | 5 | 7 | 5 | 5 |
| GR-L2 | 5 | 30 | 18.4 | 18.4 |
| GR-L3 | 5 | 41 | 25 | 25 |
| GR-L4 | 5 | 42 | 30.2 | 30.2 |
| GR-L5 | 5 | 42 | 28.4 | 28.4 |
| SS | 5 | 0 | 0 | 0 |
| TS-full | 5 | 630 | 132.8 | 37.6 |

### 4.2 Judge 설계

- 평가 기준은 `comprehensiveness`, `diversity`, `empowerment`, `directness` 4개이다.
- judge는 prompt-level metric-batch 방식이다. 즉 `질문 1개 × metric 1개 × repeat 1회`마다 8개 조건의 답변을 넣고 `C(8,2)=28`개 pairwise 비교를 한 번에 평가했다.
- 전체 judge call 수는 `5문항 × 4 metric × 5 repeats = 100 calls`이고, pairwise 비교 수는 `100 × 28 = 2,800`이다.
- win/loss/tie는 각각 `100/0/50`으로 점수화했고, 아래 matrix는 row condition이 column condition을 이긴 평균 win rate이다.

## 5. Experiment 1 결과: LLM-as-a-Judge

### 5.1 comprehensiveness

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GR-L0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L1 | 100 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L2 | 100 | 100 | 50 | 0 | 0 | 0 | 0 | 0 |
| GR-L3 | 100 | 100 | 100 | 50 | 0 | 0 | 0 | 0 |
| GR-L4 | 100 | 100 | 100 | 100 | 50 | 0 | 0 | 0 |
| GR-L5 | 100 | 100 | 100 | 100 | 100 | 50 | 0 | 0 |
| SS | 100 | 100 | 100 | 100 | 100 | 100 | 50 | 12 |
| TS-full | 100 | 100 | 100 | 100 | 100 | 100 | 88 | 50 |

### 5.2 diversity

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GR-L0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L1 | 100 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L2 | 100 | 100 | 50 | 0 | 0 | 0 | 0 | 0 |
| GR-L3 | 100 | 100 | 100 | 50 | 0 | 0 | 0 | 0 |
| GR-L4 | 100 | 100 | 100 | 100 | 50 | 0 | 0 | 0 |
| GR-L5 | 100 | 100 | 100 | 100 | 100 | 50 | 0 | 0 |
| SS | 100 | 100 | 100 | 100 | 100 | 100 | 50 | 14 |
| TS-full | 100 | 100 | 100 | 100 | 100 | 100 | 86 | 50 |

### 5.3 empowerment

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GR-L0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L1 | 100 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L2 | 100 | 100 | 50 | 0 | 0 | 0 | 0 | 0 |
| GR-L3 | 100 | 100 | 100 | 50 | 0 | 0 | 0 | 0 |
| GR-L4 | 100 | 100 | 100 | 100 | 50 | 0 | 0 | 0 |
| GR-L5 | 100 | 100 | 100 | 100 | 100 | 50 | 0 | 0 |
| SS | 100 | 100 | 100 | 100 | 100 | 100 | 50 | 8 |
| TS-full | 100 | 100 | 100 | 100 | 100 | 100 | 92 | 50 |

### 5.4 directness

| condition | GR-L0 | GR-L1 | GR-L2 | GR-L3 | GR-L4 | GR-L5 | SS | TS-full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GR-L0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L1 | 100 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GR-L2 | 100 | 100 | 50 | 0 | 0 | 0 | 0 | 0 |
| GR-L3 | 100 | 100 | 100 | 50 | 0 | 0 | 0 | 0 |
| GR-L4 | 100 | 100 | 100 | 100 | 50 | 0 | 0 | 0 |
| GR-L5 | 100 | 100 | 100 | 100 | 100 | 50 | 0 | 0 |
| SS | 100 | 100 | 100 | 100 | 100 | 100 | 50 | 2 |
| TS-full | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 50 |

### 5.5 조건별 평균 win rate 요약

| Metric | Condition | Avg win vs all others | Win vs SS | Win vs TS-full |
| --- | --- | --- | --- | --- |
| comprehensiveness | GR-L0 | 0 | 0 | 0 |
| comprehensiveness | GR-L1 | 14.3 | 0 | 0 |
| comprehensiveness | GR-L2 | 28.6 | 0 | 0 |
| comprehensiveness | GR-L3 | 42.9 | 0 | 0 |
| comprehensiveness | GR-L4 | 57.1 | 0 | 0 |
| comprehensiveness | GR-L5 | 71.4 | 0 | 0 |
| comprehensiveness | SS | 87.4 |  | 12 |
| comprehensiveness | TS-full | 98.3 | 88 |  |
| diversity | GR-L0 | 0 | 0 | 0 |
| diversity | GR-L1 | 14.3 | 0 | 0 |
| diversity | GR-L2 | 28.6 | 0 | 0 |
| diversity | GR-L3 | 42.9 | 0 | 0 |
| diversity | GR-L4 | 57.1 | 0 | 0 |
| diversity | GR-L5 | 71.4 | 0 | 0 |
| diversity | SS | 87.7 |  | 14 |
| diversity | TS-full | 98 | 86 |  |
| empowerment | GR-L0 | 0 | 0 | 0 |
| empowerment | GR-L1 | 14.3 | 0 | 0 |
| empowerment | GR-L2 | 28.6 | 0 | 0 |
| empowerment | GR-L3 | 42.9 | 0 | 0 |
| empowerment | GR-L4 | 57.1 | 0 | 0 |
| empowerment | GR-L5 | 71.4 | 0 | 0 |
| empowerment | SS | 86.9 |  | 8 |
| empowerment | TS-full | 98.9 | 92 |  |
| directness | GR-L0 | 0 | 0 | 0 |
| directness | GR-L1 | 14.3 | 0 | 0 |
| directness | GR-L2 | 28.6 | 0 | 0 |
| directness | GR-L3 | 42.9 | 0 | 0 |
| directness | GR-L4 | 57.1 | 0 | 0 |
| directness | GR-L5 | 71.4 | 0 | 0 |
| directness | SS | 86 |  | 2 |
| directness | TS-full | 99.7 | 98 |  |

### 5.6 해석

- v3 pilot의 judge 결과는 level이 깊어질수록 GR-L0-L5 내부에서는 후속 level이 앞선 level보다 자주 선택되는 패턴을 보였다.
- 다만 SS와 TS-full은 다수 metric에서 GraphRAG level 조건을 상대로 높은 win rate를 보였다. 이는 특허 데이터에서 5문항이 비교적 구체적인 증거/사례를 요구했고, SS/TS-full이 source text 또는 text-unit 기반 근거를 더 많이 노출했기 때문으로 해석된다.
- 따라서 이번 EXP 1의 결론은 `GraphRAG가 우월하다`가 아니라 `v3 GraphRAG report level별 질의 실험이 정상 실행되었고, 현재 조건에서는 TS-full/SS가 강한 baseline으로 관찰되었다`이다.

## 6. Experiment 2 결과: Claim 기반 검증

Experiment 2는 각 답변에서 factual claim을 추출하고, 평균 claim 수를 comprehensiveness proxy로, claim cluster 수를 diversity proxy로 해석한다. 아래 표는 조건별 5문항 평균이다.

| Condition | Avg claims | Avg clusters t=0.5 | Avg clusters t=0.6 | Avg clusters t=0.7 | Avg clusters t=0.8 |
| --- | --- | --- | --- | --- | --- |
| GR-L0 | 21 | 19.6 | 17.8 | 15.4 | 11.8 |
| GR-L1 | 19.4 | 18.4 | 16.2 | 13.8 | 10.6 |
| GR-L2 | 17.4 | 16.6 | 15.8 | 13.8 | 10.4 |
| GR-L3 | 20.2 | 18.6 | 16.2 | 14.2 | 10 |
| GR-L4 | 19.4 | 18.2 | 16.6 | 13.8 | 9.8 |
| GR-L5 | 24.2 | 22.6 | 20.4 | 17 | 11.4 |
| SS | 19.2 | 18 | 15.2 | 13.4 | 9.4 |
| TS-full | 21.4 | 20.2 | 19.2 | 17.4 | 13.2 |

### 6.1 해석

- 평균 claim 수 기준으로는 `GR-L5`와 `TS-full`이 상대적으로 높다. 이는 깊은 community level 또는 full-source 요약이 더 많은 factual statement를 생성했음을 의미한다.
- cluster 기준에서도 `GR-L5`와 `TS-full`이 높게 나타나 diversity proxy가 상대적으로 강하다.
- 그러나 claim extraction은 judge와 달리 1회 실행이며, 5문항 pilot이므로 통계적 유의성 검정의 근거로 쓰기보다는 EXP 1의 경향을 보조 확인하는 용도로 사용해야 한다.

## 7. 비용, 시간, 실패율

| Phase | Calls | Input tokens | Output tokens | Estimated cost | Retries |
| --- | --- | --- | --- | --- | --- |
| map | 3,967 | 46,313,489 | 356,326 | $7.1607 | 3 |
| judge | 100 | 875,415 | 95,642 | $0.1887 | 0 |
| reduce | 35 | 182,418 | 36,584 | $0.0493 | 0 |
| claim_extraction | 40 | 44,321 | 20,389 | $0.0189 | 0 |
| ss_answer | 5 | 57,324 | 3,886 | $0.0109 | 0 |
| question_generation | 1 | 153 | 189 | $0.0023 | 0 |
| embedding | 5 | 143 | 0 | $0.0000 | 0 |

| 항목 | 값 |
| --- | --- |
| 총 실행 시간 | 71.3분 |
| 총 API calls | 4,153 |
| 총 input tokens | 47,473,263 |
| 총 output tokens | 513,016 |
| EXP 추정 비용 | $7.4309 |
| Retry | 3 |
| JSON failures | 2 |
| JSON failure rate | 0.050% |

## 8. 논문 Appendix 대응 검증

GraphRAG 논문의 Appendix A-G를 기준으로, 현재 v3 특허 데이터에서 확인 가능한 항목과 제한되는 항목을 분리했다. 결론적으로 `Entity/Relationship 추출`, `Community 계층`, `System prompt`, `Judge metric`, `Claim 기반 보조 검증`은 현재 산출물로 확인 가능하다. 반면 `gleaning 반복 ablation`, `context window ablation`, `125문항 통계 검정`은 이번 5문항 pilot 범위에서는 확인할 수 없다.

### 8.1 Appendix별 확인 결과

| Appendix 항목 | 논문 내용 | v3 확인 여부 | 현재 데이터 확인 결과 | 보고서 해석 |
| --- | --- | --- | --- | --- |
| A.1 Entity/Relationship extraction | LLM이 entity name/type/description과 relationship source/target/description을 구조화해 추출 | 확인 가능 | entity 38,344개, entity reference 86,362개, relationship 70,425개 생성. `extract_graph.txt`에서 특허용 entity type을 사용했다. | 원논문의 graph extraction 구조는 v3에서도 재현되었고, 도메인 특화 타입으로 수정되었다. |
| A.2 Self-reflection / gleaning | 추출 후 누락 entity를 다시 묻는 self-reflection 반복이 entity reference 수에 영향 | 부분 확인 | v3 설정은 chunk `1200`, overlap `100`, `max_gleanings=1`이다. text unit은 8,341개, 총 7,350,105 tokens이다. | 현재 실험은 gleaning ablation이 아니라 `max_gleanings=1` 고정 실행이다. 반복 수별 성능 비교는 별도 실험이 필요하다. |
| B. Community detection example | Leiden 기반 계층 community를 만들고 L0/L1 등 level별 구조를 해석 | 확인 가능 | L0-L7 community가 생성되었고, L0 74개, L1 1,250개, L2 4,553개이다. community report는 8,166/8,167개 생성되었다. | 논문의 community 계층 구조는 v3 데이터에서도 확인된다. 단, L3 community 1개 report만 누락되었다. |
| C. Context window selection | 8k/16k/32k/64k context window ablation 후 효율적인 context 크기 선택 | 부분 확인 | v3 community report 생성은 `max_input_length=5000`, `max_length=1200`로 실행했다. EXP 답변 map batch 평균은 GR-L0 1, GR-L1 7, GR-L2 30, TS-full 630이다. | 원논문식 context window 크기 비교는 수행하지 않았다. 다만 TS-full이 훨씬 많은 context batch를 요구한다는 비용/시간 패턴은 현재 데이터에서도 확인된다. |
| D. Example answer comparison | 동일 질문에 대한 조건별 답변을 4개 metric으로 pairwise 비교 | 확인 가능 | v3는 5문항 x 4 metric x 5 repeats = 100 judge calls, 2,800 pairwise comparisons를 생성했다. directness 평균은 SS vs GR 100%, TS-full vs GR 100%이다. | 현재 특허 pilot에서는 SS/TS-full이 직접성 metric에서 강하게 선택되어, GraphRAG 답변의 압축/요약 손실 가능성을 보여준다. |
| E. System prompts | Element extraction, community summary, global answer generation 등 핵심 system prompt 제공 | 확인 가능 | v3 prompt 폴더에는 13개 prompt가 존재한다. 핵심 파일은 `extract_graph.txt`, `community_report_graph.txt`, `global_search_map_system_prompt.txt`, `global_search_reduce_system_prompt.txt`이다. | Appendix E의 prompt 구조는 현재 workspace prompt 파일로 대응 가능하며, 특허 전용 추출 기준은 `extract_graph.txt`에 반영되어 있다. |
| F. Evaluation prompts and metrics | Comprehensiveness, diversity, empowerment, directness 4개 평가 기준 | 확인 가능 | v3 EXP 1은 4개 metric을 그대로 사용했고, judge JSON failure rate는 0.050%이다. | 평가 프롬프트 구조와 metric 정의는 구현되었다. 모델은 비용 절감을 위해 `gpt-4o-mini`를 사용했으므로 원논문 judge와 동일 조건은 아니다. |
| G. Statistical analysis | 125문항 x 5회 평가 결과에 Shapiro-Wilk, Wilcoxon signed-rank, Holm-Bonferroni 적용 | 제한 | 현재 v3는 5문항 pilot이며 judge rows는 100개이다. 표본 수가 작아 원논문식 유의성 검정을 결론 근거로 쓰지 않았다. | 보고서에서는 win-rate matrix와 claim proxy를 기술통계로만 해석해야 한다. 통계 검정은 125문항 이상 확장 후 적용하는 것이 맞다. |
| Experiment 2 claim analysis | 답변에서 factual claim을 추출하고 claim 수/cluster 수를 comprehensiveness/diversity proxy로 사용 | 확인 가능 | claim extraction은 40/40 완료되었다. 평균 claim 수 최고 조건은 `GR-L5` 24.2개이며, t=0.7 cluster 평균은 17개이다. | 원논문식 claim 기반 보조 검증은 v3에도 적용되었지만, 1회 추출과 5문항 pilot이므로 보조 지표로만 사용한다. |

### 8.2 현재 데이터에서 직접 확인 가능한 내용

| 확인 항목 | v3 산출물 | 대응되는 Appendix |
| --- | --- | --- |
| Graph extraction | entity 38,344, relationship 70,425, entity reference 86,362 | Appendix A.1 직접 확인 |
| Community hierarchy | L0-L7 생성, report completeness 8,166/8,167 | Appendix B 직접 확인 |
| Prompt mapping | basic_search_system_prompt.txt, community_report_graph.txt, community_report_text.txt, drift_reduce_prompt.txt, drift_search_system_prompt.txt, extract_claims.txt, extract_graph.txt, global_search_knowledge_system_prompt.txt ... | Appendix E 직접 확인 |
| Judge metric | 100 judge calls, 2,800 pairwise comparisons, JSON failure 0.050% | Appendix F 직접 확인 |
| Claim proxy | 40 claim rows, 최고 평균 claim 조건 GR-L5 | Experiment 2 보조 검증 |

### 8.3 현재 데이터에서 제한되는 내용

| 제한 항목 | 현재 상태 | 필요한 추가 실험 |
| --- | --- | --- |
| Self-reflection ablation | `max_gleanings=1`로 고정했으므로 0/1/2/3회 반복 비교는 없음 | 추출량 민감도 비교를 하려면 indexing 재실행 필요 |
| Context window ablation | 8k/16k/32k/64k 비교는 수행하지 않음 | 현재는 `max_input_length=5000` 설정과 map batch 수만 확인 가능 |
| Statistical significance | 5문항 pilot이라 Wilcoxon/Holm-Bonferroni 검정을 적용하지 않음 | 125문항 이상 확장 후 재검정 필요 |
| Judge model equivalence | 원논문 judge와 동일 모델 조건이 아님 | 비용 때문에 `gpt-4o-mini` judge를 사용한 pilot으로 명시 |

### 8.4 Appendix 기준 최종 판단

- 현재 v3 보고서는 Appendix E/F의 prompt/evaluation 구조를 반영했고, Appendix A/B의 graph construction과 community hierarchy는 실제 산출물로 확인된다.
- Appendix C의 핵심인 context window 선택 실험은 수행하지 않았으므로, `TS-full이 많은 context batch를 요구한다`는 운영 관찰만 가능하다.
- Appendix G의 통계 분석은 125문항 이상에서 의미가 있다. 이번 결과는 pilot 보고서의 기술통계로 해석하고, 유의성 주장에는 사용하지 않는 것이 맞다.
- 따라서 `Appendix 내용을 내가 분석한 데이터에서 확인할 수 있는가`에 대한 답은 `구조와 산출물 검증은 가능하지만, ablation/statistical appendix는 추가 실험 없이는 제한적`이다.

## 9. 한계와 다음 단계

- L3 community report 1개가 누락되었으므로 L3 조건은 완전한 level report가 아니다. 전체 규모에서는 영향이 작지만, 엄밀한 실험에서는 누락 report 재생성이 필요하다.
- 질문 수가 5개이므로 원논문의 125문항 결과처럼 일반화할 수 없다.
- Judge와 Claim 모델을 `gpt-4o-mini`로 낮췄기 때문에 원논문 GPT-4 계열 평가와 품질이 다를 수 있다.
- TS-full은 비용이 가장 크지만 이번 pilot에서는 강한 baseline으로 나타났다. 125문항 전체 확장 시 비용/시간 문제가 가장 큰 병목이다.
- 다음 단계는 질문 수 확대 전, query prompt와 GraphRAG community report의 특허 도메인 grounding을 더 강화해 SS/TS-full 대비 GraphRAG의 장점이 나타나는 질문군을 분리하는 것이다.
