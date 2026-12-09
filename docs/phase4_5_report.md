# Phase 4.5 CUDA 이전 및 실험 확장

기준은 Phase 4 `0dcd8c9c8aefe051427b6d2e1d698b01799cbd0e`, 이전 Replay `72f09beaca89919c74bee144473a780521ce05b3`, 공식 Adaptive-RAG `0c88670af8707667eb5c1163151bb5ce61b14acb`다. 원래 두 브랜치의 실험과 고정 LoRA를 보존했다. 이 단계의 산출물은 Colab에서 실측할 수 있는 파이프라인과 과거 사용 이력이 명시된 문항 계획이다. [실행 가이드](colab_setup_guide.md) · [Drive 이전 목록](artifact_transfer_manifest.md) · [제출 일정](deadline_execution_plan.md)

## 고정 코호트와 비용 추정의 독립성

- **Offline Replay**는 기존 공식 전략별 답변 54,000행의 모델별 행 수와 6,000개의 FLAN-T5-XL 문항에 대한 18,000행 완전 triplet을 검증했다. 공식 Dev에서 분류기 네 분할, 역사 Test, 프롬프트와 ID·정규화 질문 및 문자 3–5 gram cosine 0.95 검사를 적용했다. 유지된 **1,707개는 Development 적합용**, 공식 Test **3,000개는 이전 연구에 이미 사용된 역사적 Test 재분석용**이다. 이 캐시에서 독립적인 신규 Test는 0개다. retrieval step은 비용 대리변수이고, 기존 캐시에 per-question 실제 latency·tokens는 없다.
- **Live 평가**는 6개 데이터셋에 각 50개와 seed 13370을 고정했다. Single-hop 150개, Multi-hop 150개이며, MuSiQue와 2Wiki는 공개 라벨 QA의 과거 실험 밖 raw dev에서 각각 **50개 미관측 문항**을 선정했다. 나머지 4개 데이터셋의 총 **200개**에는 이전 Offline 연구에서 관찰한 공식 QA Test임을 표시했다. 분류기 네 분할과 Phase 2/3 smoke, Phase 4 Dev/봉인 Test, set 1 프롬프트 ID를 제외했고 질문 텍스트 SHA와 유사도 검사를 기록했다. 신규는 이 연구에서의 관찰 이력 기준이다.
- **장치 benchmark**는 Phase 4 Development 앞의 동일 10개, 풀 MuSiQue BM25, 디코딩 및 최대 예산(입력 6,000, 출력 200), set 1과 Phase 4의 B=15·C=6 검색 설정으로 잠갔다. 쌍체 MPS 참조 성능은 실제 질문×전략 행과 연결한다. 속도비는 MPS와 Colab의 전체 실행 스택을 비교한다. [300문항 manifest](../configs/colab/live_test_manifest.json) · [10문항 manifest](../configs/colab/benchmark_manifest.json)

## 코퍼스 조사

| 코퍼스 | 요구 문단 | 압축 원천 확인 | 압축 해제 및 ES 여유 공간 계획 |
| --- | ---: | --- | --- |
| DPR Wikipedia | 21,015,324 | 공식 URL 응답 HTTP 200, 4,694,541,059 bytes | HF 자료의 처리 split 약 13.8GB는 raw TSV의 실측이 아니다. 모델 캐시를 받은 뒤 로컬 55GiB 이상부터 검토하고, 03에서 실제 파일·인덱스 크기와 시간을 기록 |
| HotpotQA abstracts | 5,233,329 | 원본 Stanford URL은 로컬 연결 실패. 압축 크기 미확인 | Colab에서 공식 소스 확인 후 03 실행. 로컬 계획상 20GiB는 최소 점검값이며 실제 압축 해제·인덱스 용량과 시간은 미측정 |
| 2Wiki | 430,225 | 259,216,602 bytes 및 SHA 검증됨 | 원본 train/dev/test JSON 합계 819,262,871 bytes. ES와 구축 시간은 완전 구축 후 기록 |
| MuSiQue | 139,416 | 272,049,578 bytes 및 SHA 검증 | 전체 6개 raw 파일 891,530,893 bytes, 이번 Mac의 기본 샤드 약 88MB. 8.19.9 스냅샷 복원 검증 |

DPR과 Hotpot의 ES 용량·구축 시간 및 Colab 디스크, Drive 계정 잔여량은 03과 사용자 계정에서 확인한다. Wikipedia는 세 단일 홉 데이터셋이 공유하고 나머지 코퍼스는 한 번에 하나씩 구축하거나 검증된 snapshot에서 복원한다. 전체 문서 수, 마핑, upstream, SHA와 실제 BM25 probe를 검증한 인덱스로만 Live 실행한다. 복구 대안으로 공식 retrieval trace를 사용할 경우 별도 cached-retrieval 실험으로 보고한다. [DPR corpus 자료](https://huggingface.co/datasets/facebook/wiki_dpr/commit/80d4f4b79770f054e1744a56d9f8348a2b44cb4f) · [HotpotQA 원천 형식](https://hotpotqa.github.io/wiki-readme.html)

디스크와 시간 계획에만 문단당 primary store 0.6–1.5kB, ES 순처리 500–2,000문단/초를 가정했다. MuSiQue 로컬의 약 631B/문단을 참고했으며 문단 길이와 병합에 따라 편차가 크다.

| 미실측 코퍼스 | primary store 산술 범위 | 인덱싱 시간 산술 범위 |
| --- | ---: | ---: |
| DPR Wikipedia | 12.6–31.5GB | 2.9–11.7시간 |
| HotpotQA abstracts | 3.1–7.8GB | 0.7–2.9시간 |
| 2Wiki | 0.26–0.65GB | 3.6–14.3분 |

다운로드, 압축 해제, 모델 캐시, ES 설치와 병합용 임시 저장 공간은 위 표 밖의 비용이다.

## 지원 및 실측 상태

공통 경로에 CUDA 동기화, allocated/reserved peak·device 확인, 안전한 FP16/FP32, 명시적 original/blocked Attention 선택을 넣었다. CPU는 FP32로만 실행한다. Phase 2의 upstream decomposition과 검색 ranker를 재사용한다. 질문×전략마다 읽을 수 있는 시도 파일과 오류를 atomic rename으로 보존하고, 동일한 검증 설정에서 이미 성공한 질문은 재개 시 재사용한다.

Mac에서 CPU와 MPS로 Phase 4의 동일 10문항에 대한 FP32 LoRA를 각각 실행했다. Argmax는 두 장치 모두 기존 MPS 기록과 10/10 일치했다. 기존 MPS와 확률의 최대 절대 차이는 새 MPS 실행에서 0, CPU에서 약 `5.96e-7`이었다. MPS의 FP16 FLAN-T5-XL 짧은 생성과 실시간 A/B/C 1문항도 성공했다. 전체 MuSiQue 인덱스의 BM25 검사에서 스냅샷 복원 전후 문단 139,416개와 probe 상위 3개 ID·점수가 일치했다. 같은 A/B/C 실행을 다시 호출하면 3건 모두 건너뛰었고, 기존 테스트 20개가 통과했다.

Offline Replay의 LoRA 확률 추출도 Mac에서 Dev 1,707개와 역사 Test 3,000개를 각각 완료했다. Dev 파일과 Test 파일에서 문항 키 교집합은 0개였다. 결과는 로컬 캐시에 보존했다. 초기 CPU 진단은 PEFT 자동 배치가 MPS를 선택해 중단됐으며, adapter에도 장치를 명시해 수정했다. 첫 인덱싱 시도에서는 디스크 할당 조건으로 shard가 준비되지 않아 재시도했다. 로컬 Elasticsearch에 12/8/5GB 워터마크를 적용하고 완전한 문서 수와 BM25 결과를 확인했다. [기계 판독 로컬 실측](../results/phase4_5/local_validation.json)

이 Mac에는 CUDA 장치가 없다. Colab의 CUDA, Linux 설치 및 Elasticsearch, 원본/blocked 장문 출력 비교, 실제 가속비, 300문항 소요 시간, 계정 Compute Unit은 해당 Colab 런타임의 측정이 필요하다. 기존 Phase 4 MPS 결과와 여기에서 추가로 실행한 로컬 점검은 CUDA 데이터와 섞지 않는다.

## Phase 5 입력

오프라인 적합과 비용 규모 결정에는 `development_fit.jsonl.gz` 또는 Phase 4의 MPS paired Development만 사용한다. proxy retrieval steps와 실측 지연 비용은 서로 다른 목적함수로 관리한다. 체크포인트, raw/보정 확률 선택, 손실 행렬, 비용 함수와 lambda를 Dev에서 확정해 저장한 뒤 역사적 Test와 진짜 미관측 Live를 각각 평가한다. 선택기를 동결한 뒤 `dataset`, `question_id`, `strategy`를 담은 JSONL을 `colab_runs.py live --mode policy --policy-plan <파일>`로 넘길 수 있다. 이 모드는 선택된 전략만 실제 실행하며, 파일 SHA를 기록한다. 정책 자체의 선택 시간은 별도로 기록한다.
