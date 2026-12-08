# Adaptive-RAG 원본 호환성

2026-12-08 KST 기준. 공식 저장소의 원격 HEAD와 로컬 소스를 `0c88670af8707667eb5c1163151bb5ce61b14acb`로 대조했다. 확장 저장소 기준 커밋은 `72f09beaca89919c74bee144473a780521ce05b3`이다. [공식 소스](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb) · [NAACL 논문](https://aclanthology.org/2024.naacl-long.389/)

## 아키텍처와 포팅 범위

| 구성 | 원본 동작 | 로컬 포팅 방법 |
| --- | --- | --- |
| T5-Large 분류기 | 질문을 입력해 첫 디코더 스텝의 A·B·C 토큰 점수만 모아 softmax한다. Argmax는 A(0회 검색), B(단일 검색), C(다단계 검색)를 고른다. | 같은 토크나이저와 라벨 토큰 ID를 유지한다. 라벨 점수는 FP32로 변환해 softmax하고 동일한 벡터를 두 라우터에 전달한다. |
| FLAN-T5-XL 생성기 | `llm_server/serve.py`가 encoder–decoder 모델과 토크나이저를 로드하고 `/generate/`에서 생성한다. 입력을 `.cuda()`로 보내며 모델 분기에서 CUDA 장치 수 및 BF16 지원을 확인한다. | Hugging Face 생성 인터페이스와 원본 프롬프트·종료 조건을 유지하고 모델과 입력을 명시적으로 MPS에 올린다. `max_input`은 토크나이즈 뒤 길이도 기록해 적용을 검증한다. |
| Zero / Single | `nor_qa`는 질문 기반 생성, `oner_qa`는 BM25 한 번 뒤 근거 문단과 질문으로 생성한다. | `base_configs/`와 원본 실행 스크립트에서 corpus, 프롬프트, 상위 문단 수 및 순서를 고정한다. |
| BM25 | FastAPI 검색 서버가 Elasticsearch에 제목·문단 텍스트 `match`를 보내고 필요에 따라 제목·문단 유형·초록을 필터링한다. NQ·TriviaQA·SQuAD는 DPR Wiki, 세 multi-hop 데이터는 각 corpus를 쓴다. | Elasticsearch/Lucene을 우선 검증한다. 기존 mapping, 제목·문단의 `english` analyzer, BM25, 문서 ID와 동점 정렬을 유지하고 로컬 포트에서 실행한다. |
| Multi / IRCoT | 질문으로 BM25를 시작하고 근거를 모은다. 생성한 추론 문장을 다음 검색 질의로 사용한다. 문단 상한과 답 추출 조건으로 반복을 종료한 뒤 누적 근거로 최종 답변을 생성한다. | 상태 전이와 질의 구성, 문단 중복 처리, 종료 규칙을 유지한다. HotpotQA XL의 기준 IRCoT 구성 예는 단계당 6개 검색·누적 문단 상한 15개·모델 토큰 한도 6,000이다. 유효값은 데이터셋별 런처 오버라이드까지 확인한다. |

[분류기 평가 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run_classifier.py) · [LLM 서버](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/llm_server/serve.py) · [ES 검색](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/retriever_server/elasticsearch_retriever.py) · [검색 인덱스 생성 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/retriever_server/build_index.py) · [HotpotQA XL IRCoT 설정](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/base_configs/ircot_qa_flan_t5_xl_hotpotqa.jsonnet) · [IRCoT 논문](https://aclanthology.org/2023.acl-long.557/)

원본 README는 Python 3.8과 PyTorch `1.13.1+cu117`을 설치한다. 요구사항에는 Torch <2, 특정 Transformers Git 커밋, Accelerate 0.15.0, protobuf 3.19.0, typing-extensions <4.6, Elasticsearch Python 클라이언트 7.9.1, FastAPI/Uvicorn, Jsonnet, spaCy/NLTK, diskcache가 섞여 있다. 공식 XL 분류기 훈련 스크립트는 `CUDA_VISIBLE_DEVICES`로 실행된다. Phase 1은 Python 3.12 네이티브 wheel로 추론만 검증했다. 후속 포팅에서 서버·검색·학습 의존성은 각 운영 경로가 필요할 때 분리해 검증한다. 원본 `llm_client_generator.py`는 `~/.cache/llmcalls`에 일부 호출을 저장한다. Phase 2 실측 경로는 호출 캐시를 우회하고 로컬 생성 및 검색 횟수를 로그에 남긴다. [공식 설치 지침](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/README.md) · [요구사항](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/requirements.txt) · [LLM 클라이언트](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/commaqa/models/llm_client_generator.py)

## 공식 FLAN-T5-XL용 분류기와 Silver Label

**공식 학습 완료 T5-Large 분류기 체크포인트를 확보하지 못했다.** 공식 README는 직접 학습을 안내하고, 해당 커밋 트리·원격 태그·GitHub Releases에서 가중치 배포를 확인하지 못했다. 이슈 #16에는 가중치 공개 요청이 있으며, 이슈 #7의 저자 답변은 학습 중 체크포인트 저장에 관한 것이다. FlashRAG가 소개한 제3자 분류기의 익명 Hugging Face API 조회는 HTTP 401을 반환했다. 접근 제한과 비공개 모델의 존재 여부는 이 응답만으로 구별할 수 없다. Phase 1의 `google-t5/t5-large`는 Google의 범용 사전학습 가중치이며 span infilling에 사용했다. [공식 Releases](https://github.com/starsuzi/Adaptive-RAG/releases) · [가중치 요청 #16](https://github.com/starsuzi/Adaptive-RAG/issues/16) · [학습 체크포인트 #7](https://github.com/starsuzi/Adaptive-RAG/issues/7) · [FlashRAG 재현 메모](https://github.com/RUC-NLPIR/FlashRAG/blob/main/docs/original_docs/reproduce_experiment.md)

**공식 분류기 학습 데이터는 확보 가능하다.** 고정 커밋의 Raw URL은 HTTP 200과 20,246,445바이트를 반환했다. 기존 공식 체크아웃의 아카이브를 읽기 전용으로 열어 경로와 라벨 수를 확인했다. 아카이브 SHA-256은 `9c044a3977460040f9cf88128713718f036e551a9571bd4cd7df2861a28c0902`다. 아래 경로의 접두사는 `classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/flan_t5_xl/`이다. [공식 아카이브](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/data.tar.gz)

| 파일 | 총 행 | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| `silver/train.json` | 1,292 | 424 | 671 | 197 |
| `silver/valid.json` | 1,350 | 439 | 691 | 220 |
| `binary_silver/train.json` | 3,692 | 424 | 1,871 | 1,397 |

Silver 과정은 전략별 성공 결과에서 성공한 최소 검색 전략을 A → B → C 우선순위로 라벨링하고, 세 전략이 모두 실패한 질문을 제외한다. Binary는 데이터셋의 단일·다단계 귀납편향을 보충한다. 공식 XL 실행 파일의 기본은 `binary_silver/train.json` 학습과 `silver/valid.json` 검증이다. Silver validation이 원본 QA test 예측에서 만들어졌으므로 후속 라우팅 비교에서 최종 평가 질문의 결과가 분류기 또는 비용 추정에 유입되지 않도록 qid와 질문 중복을 먼저 검사한다. [Silver 생성 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/preprocess/preprocess_utils.py) · [FLAN-T5-XL 훈련 실행 파일](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run/run_large_train_xl.sh)

### 로컬 재학습 경로

공식 combined split과 초기 T5-Large 리비전을 고정하고 `question` → `answer` 시퀀스 학습 및 동적 패딩을 유지한다. 원본 최대 입력 384, 학습률 3e-5, 배치 32와 epoch 후보 15/20/25/30/35를 재현 기준으로 기록한다. MPS에서는 생성기를 내린 상태로 micro-batch 1부터 시작하고 gradient accumulation으로 유효 배치 32를 맞추는 소규모 파일럿이 먼저 필요하다. FP32 AdamW 전체 학습은 7.38억 파라미터에 가중치·gradient·두 optimizer moment만 약 11 GiB이고 activations, 체크포인트, OS 사용량은 별도다. 실측에서 메모리가 모자라면 gradient checkpointing이나 경량 optimizer/LoRA 구성의 차이를 명시한다. 동일한 로컬 학습 체크포인트와 분리된 검증 세트를 두 라우터에 공유한다. [공식 훈련 실행 파일](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run/run_large_train_xl.sh)

## 검색 인덱스와 디스크

| 인덱스 | 공식 문단 수 | 제3자 재현 인덱스 예시 |
| --- | ---: | ---: |
| HotpotQA | 5,233,329 | 2.1 GB |
| 2WikiMultihopQA | 430,225 | 235.4 MB |
| MuSiQue | 139,416 | 81.9 MB |
| Wiki (DPR) | 21,015,324 | 13.3 GB |

원본이 보장하는 수치는 문단 수다. GB/MB는 별도 연구의 Elasticsearch 보고값이며 환경·shard·mapping에 따라 달라진다. 인덱스 합계 예시는 약 15.7 GB다. DPR의 압축 원본은 HEAD로 4,694,541,059바이트(~4.37 GiB)를 확인했다. 원본 절차는 Wiki TSV를 풀고 CSV reader와 bulk iterator로 문단을 넘겨 인덱싱한다. 압축본, 풀린 TSV, 모델 캐시, 나머지 corpus, ES segment merge 여유 공간이 동시에 필요하다. DPR 텍스트의 별도 Arrow 표현은 약 12.83 GiB로, 추출 TSV의 실측값 대신 규모 추정에만 썼다. 모델 캐시 13.36 GiB, 보고된 인덱스, DPR 압축본과 텍스트 규모 추정치를 함께 보관하면 약 46 GiB이며 다른 원본 corpus, ES 임시 병합 공간 및 운영체제 여유가 추가된다. Phase 2는 먼저 작은 corpus로 확인하고 대규모 인덱싱 전에 작업 디스크를 다시 산정한다. 7.10.2 배포 URL의 HEAD는 Darwin aarch64에서 404, Darwin x86_64와 Linux aarch64에서 200을 반환했다. Mac 로컬 실행에는 호환 ARM64 ES와 연결 클라이언트가 필요하다. 해당 조합에서 동일 문서의 상위 ID와 순서를 비교한 뒤 채택한다. [공식 인덱싱 지침](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/README.md) · [AQA 인덱스 실측](https://github.com/informagi/AQA) · [DPR 다운로드](https://github.com/facebookresearch/DPR/blob/main/dpr/data/download_data.py) · [Elastic 플랫폼 지원](https://www.elastic.co/support/matrix) · [DPR 텍스트 데이터 크기 메타데이터](https://huggingface.co/datasets/facebook/wiki_dpr/commit/80d4f4b79770f054e1744a56d9f8348a2b44cb4f)

공식 QA `processed_data.tar.gz`와 DPR NQ·TriviaQA·SQuAD의 dev/train 압축본 6개는 HEAD 200을 반환했다. MuSiQue Drive 항목도 200 및 `application/octet-stream`이었다. 2Wiki Dropbox는 200과 JSON을 반환해 ZIP 본문은 확인하지 못했다. 이 맥에서 HotpotQA의 CMU 호스트 이름 조회와 Stanford 문단 아카이브 연결은 실패했다. 이 항목은 후속 단계에서 데이터 출처와 버전을 다시 대조해야 한다. [공식 처리 QA 아카이브](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/processed_data.tar.gz) · [원본 데이터 URL](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/download/raw_data.sh)

## Phase 1의 코드 변경

공식 Adaptive-RAG 코드와 기존 확장 저장소의 라우팅·평가 모듈 수정은 없다. 확장 브랜치에 독립적인 `scripts/check_mps.py`, `scripts/benchmark_models.py`, 공통 계측·모델 리비전, 설치·재현 스크립트, 잠금 파일과 실측 문서·JSON을 추가했다. 이 단계의 긴 컨텍스트는 스크립트에 정의한 근거와 방해 문단을 직접 제공했다. 로컬 Elasticsearch와 실시간 IRCoT 실행은 Phase 2 계획에 있다. [Phase 2 계획](phase2_plan.md)
