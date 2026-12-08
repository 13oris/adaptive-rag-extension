# 원본 대비 Phase 2 변경

공식 Adaptive-RAG `0c88670af8707667eb5c1163151bb5ce61b14acb`를 읽기 전용으로 재사용한다. Phase 2 코드는 기존 확장 브랜치에 추가했다. [고정 공식 소스](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb)

| 원본 구성 | 로컬 적용 |
| --- | --- |
| `llm_server` | CUDA 모델과 입력 배치를 명시적 MPS 배치 1로 포팅했다. 8010번 GET `/generate/` 계약과 원본 greedy 생성 예산을 유지하고 실제 입력·출력 토큰과 MPS 동기화 시간, 샘플 메모리를 추가했다. 결과의 원본 `generated_num_tokens`는 디코더 시작 토큰을 포함하며 추가한 `output_tokens`는 제외한다. |
| `retriever_server` | 네이티브 ARM64 Elasticsearch 8.19.9와 Python ES 8 클라이언트를 연결했다. 검색 query builder와 ranker는 원본 클래스를 직접 사용했다. 8000번 POST `/retrieve/`에 초 단위 실측값을 추가했다. |
| `commaqa` | 원본 reader, state machine, 추출 정규식, 유사 문단 제거, IRCoT 종료 컨트롤러, spaCy 문장 분리 호출을 사용했다. 로컬 전송에서 생성·검색 캐시를 우회하고 네트워크 요청과 상태 전이를 기록한다. 토크나이저 파일을 같은 XL 리비전에 고정했다. |
| `base_configs`와 실행 스크립트 | 공식 MuSiQue XL 세 Jsonnet 설정을 읽어 원본 런처의 prompt set 1, B top-15, C top-6, distractor 1을 적용했다. 실험 런처는 로컬 서버 주소와 강제 전략 선택을 전달한다. |
| `processing_scripts` | 원본 `process_musique.py`의 train/dev 변환 및 `make_musique_documents`를 실행했다. 공개된 Adaptive-RAG QA 평가 세트는 고정 아카이브에서 가져왔고, 라벨된 raw dev의 원본 질문·답과 전체 대조했다. ES 색인은 원본 숫자 ID를 유지하면서 재시도 가능하도록 bulk 작업을 `index`로 보낸다. |
| `classifier` | 공식 가중치 확인을 기록했고 기존 확장의 A/B/C 첫 디코더 스텝 점수 구현을 유지했다. 스모크는 직접 지정한 A/B/C로 실행된다. |
| `official_evaluation` | 기존 확장에서 고정 upstream MuSiQue의 `compute_exact`와 `compute_f1` 및 context 안의 공식 alias 규칙을 호출했다. 실패 실행의 평가값은 비워 둔다. |

## 검색 버전과 호환성

원본은 Elasticsearch 7.10.2 Linux x86_64 설치를 안내한다. 네이티브 Darwin ARM64 배포가 없고 이 Mac의 Docker daemon은 실행 중이 아니었다. 실제 RAG는 네이티브 8.19.9에 Lucene 9.12.2를 사용했다. mapping은 제목/문단/URL에 원본과 같은 `english` analyzer, 검색 점수는 기본 BM25 `k1=1.2`, `b=0.75`, `discount_overlaps=true`다. 포트는 loopback에 한정했다. 기본 디스크 정책이 APFS 사용률 90%를 경고해, 격리된 클러스터에서 low/high/flood를 남은 12/8/5GiB 기준으로 설정했다. [Elastic 8.19.9](https://www.elastic.co/downloads/past-releases/elasticsearch-8-19-9) · [BM25 기본 설정](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/index-modules-similarity.html) · [7.10.2 ARM64 컨테이너 옵션](https://www.docker.elastic.co/r/elasticsearch/elasticsearch-oss)

7.10.2의 공식 Darwin x86_64 배포는 Rosetta의 별도 loopback 포트 19200에서 비교에 사용했다. 같은 코퍼스와 14개 실제 질의에서 top-k 문단 집합과 점수는 모두 같았으며 세 질의의 동점 순서가 달랐다. OpenAI 패키지는 upstream 모듈의 import 호환용이다. 실제 `llm_api` 경로는 고정 모델과 로컬 generation endpoint로 제한했다. [BM25 버전 실측](../results/phase2/bm25_version_comparison.json)

## MPS 긴 문맥의 변경

원본 Transformers T5 encoder는 attention query 수와 key 수의 곱에 비례해 head별 position bias, logits와 FP32 softmax 중간 텐서를 확보한다. 기본 eager로 첫 Single-step을 실행했을 때 macOS Swap이 16,243MiB까지 올라가 해당 로컬 프로세스를 중지했다. Phase 2의 긴 문맥 경로는 query 축을 256개씩 나눠 각 행의 상대 위치 bias, 모든 key에 대한 softmax, value 가중합을 계산한다. 입력 토큰이나 문서를 이 변경으로 버리지 않는다. 디코더와 1,024토큰 이하 encoder 실행에는 원래 코드를 사용한다. 실제 MPS에서 padding mask와 불완전한 마지막 블록이 있는 2-layer T5를 비교해 logits 허용 오차(절대·상대 0.002)와 argmax 일치를 검증했다. [Transformers 4.57.3 T5](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/t5/modeling_t5.py) · [블록 구현](../scripts/_phase2_attention.py) · [eager 중단 실측](../results/phase2/attempts/eager/smoke_test_run.json)

## 설치 및 실행 중 확인한 호환성 문제

- NLTK의 Python 다운로더가 TLS 인증서 검증에서 실패해 리소스의 고정 커밋을 시스템 TLS를 사용하는 `curl`로 받고 SHA-256을 확인했다.
- 공식 MuSiQue raw test에 정답이 없어서 raw test를 기준으로 맞추던 검증이 실패했다. 공식 처리본 메타데이터를 raw dev와 대조해 1,000개 문항의 출처와 정답을 확인했다.
- 장문 메모리 수정을 적용한 첫 서버 워밍업에서 출력 객체 해제 뒤 장치 필드를 읽어 HTTP 500이 발생했다. 장치와 반환값을 해제 전에 읽도록 수정하고 실제 재시작 후 워밍업과 본 실행을 진행했다.
- Python 3.12가 일부 upstream 정규식 문자열의 escape에 SyntaxWarning을 냈다. 이 경로는 경고 후 실행됐으며 고정한 원본 파일은 읽기 전용으로 유지했다.
