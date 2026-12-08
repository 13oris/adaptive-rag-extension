# Phase 2 MuSiQue 로컬 재현 결과

Apple M3 16GiB, 2026-12-08 KST. 공식 Adaptive-RAG `0c88670af8707667eb5c1163151bb5ce61b14acb`와 확장 Phase 1 `456dea5`를 기준으로 했다. [원본 변경 사항](upstream_changes.md) · [설치 및 재현 명령](local_architecture.md)

## Phase 1에서 확인한 조건

| 항목 | Phase 1 실측과 Phase 2 적용 |
| --- | --- |
| Mac 및 SSD | MacBook Air M3, CPU 8코어, GPU 10코어, 통합 메모리 16GiB. Phase 2 시작 시 APFS 여유 약 44GiB. |
| MPS | `is_built`·`is_available`가 참이고 CPU와 MPS FP32 행렬곱 결과 일치. CPU fallback 비활성화 및 기본 메모리 보호. |
| 환경 | ARM64 Python 3.12.6, PyTorch 2.9.1, Transformers 4.57.3. 기존 패키지 버전을 유지하고 검색·API·NLP 의존성을 추가. |
| T5-Large | 범용 가중치의 실제 MPS 생성 및 A/B/C 계산 경로 확인. 학습 완료 질문 복잡도 분류기는 미확보. |
| FLAN-T5-XL | 캐시 리비전 `7d6315df2c2fb742f0f5b556879d730926ca9001`의 FP16 요청 구성. projection의 FP32 보존 및 배치 1 유지. |
| 공식 Silver Labels | Archive와 FLAN-T5-XL 대상 train/valid 확인. 이번 스모크의 전략 A/B/C는 지정 값. |

[Phase 1 환경](local_m3_environment.md) · [Phase 1 모델 및 메모리 실측](model_feasibility.md) · [Phase 2 분류기 상태](classifier_status.md)

## 공식 MuSiQue 데이터와 누출 확인

원본 Adaptive-RAG 다운로드 경로의 MuSiQue v1.0 ZIP을 받았다. 실제 SHA-256은 `98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd`다. `ans`와 `full`의 train/dev/test 6개를 원본 순서로 모두 읽고 upstream의 제목·문단 해시 중복 제거를 적용했다. 코퍼스에는 질문·정답 필드 없이 문단과 검색용 메타데이터만 저장했다. 질문별 문서 후보를 제한하는 corpus 필터는 사용하지 않았다. [공식 다운로드 스크립트](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/download/raw_data.sh) · [MuSiQue 공식 저장소](https://github.com/StonyBrookNLP/musique)

| 원본 파일 계열 | train | dev | test |
| --- | ---: | ---: | ---: |
| answerable | 19,938 | 2,417 | 2,459 |
| full | 39,876 | 4,834 | 4,918 |

- `ans`는 각 split에서 고유 ID였고 split 간 공통 ID는 0개였다. raw dev/test의 정규화 질문 교집합은 2개였다. `full`의 중복 ID는 각 split에서 answerable/unanswerable 변형이 짝을 이루는 원본 구조다.
- 공개 raw test에는 정답 필드가 없다. Adaptive-RAG의 배포 dev/test 각 500개는 모두 라벨이 있는 MuSiQue raw dev에서 왔으며, 두 배포 세트의 질문 ID·정규화 질문 교집합은 0개였다. 총 1,000개 문항의 질문과 정답을 해당 raw dev와 대조했고 불일치는 0개였다. 공식 평가 test와 prompt set 1의 ID·정규화 질문 교집합도 0개였다.
- `process_musique.py`로 train/dev를 재구성했다. seed 13370으로 배포 test를 제외해 dev를 샘플링하면 배포 dev의 500개 ID와 순서가 일치했다. 기존 dev 제외 파일 없이 원본 test 샘플러를 새로 돌리는 경로는 배포 test와 93개 ID만 겹쳤다. 스모크와 평가 기준에는 공식 배포 `test_subsampled.jsonl`을 사용했다. [공식 샘플러](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/processing_scripts/subsample_dataset_and_remap_paras.py) · [공식 처리본](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/processed_data.tar.gz)

## BM25와 생성 서버

네이티브 Elasticsearch 8.19.9에서 원본과 같은 **139,416개**를 확인했다. 주 shard는 1개이며 인덱싱 직후 저장 크기는 84,528,003바이트였다. 제목·문단의 영어 analyzer와 기본 BM25를 사용했다. API 실측에서 상위 문단 ID·제목·점수·문단 해시를 보관했다. 검색 API 8000, 생성 API 8010, 검색 백엔드 9200은 모두 loopback을 사용했다. [서비스 및 데이터 기록](../results/phase2/smoke_test_run.json)

기본 eager 경로는 긴 Single-step 실행 중 Swap이 16,243MiB에 달해 중단했다. 짧은 A 3회는 완료됐고, 중단 시점의 B와 후속 연결 오류는 시도 로그에 보존했다. 회복을 위해 긴 입력의 encoder attention을 query-block 단위로 계산했다. 첫 블록 방식 Single-step에서 5,410 입력 토큰을 처리했다. [원인과 검증](upstream_changes.md) · [첫 시도 로그](../results/phase2/attempts/eager/smoke_test.jsonl)

같은 139,416문단을 Rosetta에서 실행한 공식 macOS x86_64 Elasticsearch 7.10.2(Lucene 8.7.0)에도 인덱싱했다. 14개의 고유한 스모크 검색 요청에서 7.10.2와 8.19.9의 top-k 문단 집합 및 공통 문단 점수는 14/14 일치했다. 순서까지 같은 요청은 11/14였고 나머지 3개의 차이는 동점 순서였다. 영어 analyzer 샘플의 토큰도 일치했다. 실제 RAG 실행의 검색 백엔드는 8.19.9였다. [검색기 버전 비교 JSON](../results/phase2/bm25_version_comparison.json)

## 공식 평가 문항 3개 × 전략 3개

원본 스모크 9회가 모두 끝났다. 종료 패턴을 감지한 C 3회 모두 중간 추론 문장에서 유도한 새 검색 질의를 보냈다. 4-hop 질문에서는 A와 B가 각각 `Winfield`, `Waseca`를, C가 gold와 일치하는 `Green Bay`를 출력했다. 표의 EM/F1은 세 문항의 평균이며 원본 MuSiQue `AnswerMetric`으로 교차 확인했다.

| 전략 | 실행 | 실제 검색 횟수 | 실제 생성 호출 | 공식 Step | 평균 EM / F1 | 문항당 중앙 지연 | 단일 생성 최대 입력 |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| A No Retrieval | 3/3 | 0, 0, 0 | 1, 1, 1 | 0, 0, 0 | 0.000 / 0.000 | 1.31초 | 527 |
| B Single-step | 3/3 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 0.000 / 0.000 | 42.52초 | 5,506 |
| C Multi-step IRCoT | 3/3 | 4, 4, 5 | 5, 5, 6 | 4, 4, 5 | 0.333 / 0.333 | 230.65초 | 5,779 |

IRCoT의 공식 Step은 원본처럼 `Exit? No.` 횟수에 1을 더했다. API 호출 로그에서 나온 실제 검색과 생성 횟수를 각각 보관했다. 예를 들어 첫 C 실행은 질문에서 시작해 생성 문장 `The Danish Football Association is an association of football clubs in Denmark.`를 만들고, 다음 BM25 질의로 원본의 WH 단어 필터를 적용한 `The Danish Football Association an association of football clubs in Denmark.`를 보냈다.

모델 최초 로딩과 공용 API 워밍업은 문항당 지연 밖에 있다. 생성 시간은 MPS 동기화 구간이고 E2E에는 프롬프트 처리, 요청 왕복 및 공식 상태 전이가 들어간다. 스모크 구간은 약 15분이었다. 전체 MPS driver 샘플 최고값은 9.03GiB, MPS live 최고값은 7.52GiB였다. 긴 실행 중 `memory_pressure -Q` 최저 free percentage는 14%였다. 실제 생성 호출 전후의 호스트 Swap 샘플은 5.66–6.61GiB였고, eager 시도 당시의 16,243MiB보다 낮았다. 샘플 간 순간 피크의 해석에는 제약이 있다.

[원시 JSONL](../results/phase2/smoke_test.jsonl) · [CSV 요약](../results/phase2/smoke_test_summary.csv) · [실행 메타데이터](../results/phase2/smoke_test_run.json)

## 완료 범위 및 Phase 3

| 상태 | 항목 |
| --- | --- |
| 완료 | MuSiQue 전체 검색 코퍼스, BM25 API, MPS 생성 API, A/B/C 9회, 질의 및 생성 로그, 공식 평가 EM/F1 교차검증 |
| 일부 재현 | 공식 전처리 train/dev 재실행과 공식 QA 평가 파일 사용. 기존 dev 파일 없이 새로 샘플링한 test roster는 공식 배포 순서와 달랐다. |
| 미실행 | 학습 완료 T5-Large 분류기 연결, Argmax end-to-end, Cost-Sensitive Routing. 실제 분류기 부재로 선택은 직접 지정했고 확률·분류 지연은 비워 두었다. |

Phase 3에서는 공식 XL용 라벨을 기반으로 분류기를 훈련·검증할 수 있다. 같은 분류기의 A/B/C 확률로 Argmax end-to-end를 먼저 재현한 뒤 라우터 비교를 시작한다. 지금의 소규모 표는 파이프라인 동작과 계측을 검증한 결과다. 로컬 서비스를 종료해 8000·8010·9200·19200 포트가 해제된 것을 확인했다. 기존 테스트 19개와 블록 attention MPS 회귀 테스트 1개를 각각 통과했다. [분류기 상태](classifier_status.md)
