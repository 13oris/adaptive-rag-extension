# Phase 4 로컬 Adaptive-RAG 기준선

2026-12-09 KST에 Apple M3 16GiB에서 Phase 3의 T5-Large LoRA를 고정하고, MuSiQue 개발 30문항에 대한 네 가지 모드의 **실제 로컬 실행 120회**를 완료했다. 분류기 재감사에서 전체 Train 다수 클래스 기준선 대비 신호를 확인했으며, MuSiQue에서 C 고정 분류 기준선보다 낮은 성능도 기록했다. 이 결과의 범위는 MuSiQue Multi-hop QA Development다. [Phase 3.5 감사](phase3_5_classifier_audit.md)

## 문항 선정

공식 MuSiQue v1.0의 라벨이 있는 answerable raw dev 2,417개에서 분할했다. 기존 Adaptive-RAG MuSiQue 개발·시험 500개씩, 그 밖의 공식 QA Test roster, 분류기 네 분할, Phase 2/3 smoke ID와 프롬프트 세트 1의 예제를 제외했다. ID나 정규화 질문으로 1,004개, 문자 n-gram과 수동 검토의 유사 연결로 10개, 후보 내부 동일 질문으로 3개를 제외했다. 남은 2/3/4-hop 후보는 각각 736/448/216개였다. seed 13370으로 각 hop에서 20개를 뽑아 Development와 별도 QA Test에 각 10개씩 나누었다. 첫 실측 10문항에는 2/3/4-hop을 4/3/3개 포함했다. 별도 경로에 manifest를 재생성해 생성 시각을 제외한 내용이 모두 동일한지 확인했다. QA Test는 manifest에 ID와 hop만 고정했고 Phase 4 실행 대상에서 제외했다. [분할 manifest](../results/phase4/split_manifest.json) · [분할 스크립트](../scripts/prepare_phase4.py)

## 고정 설정과 계측

| 항목 | 고정 설정 |
| --- | --- |
| 분류기 | Phase 3의 FP32 T5-Large LoRA, 어댑터 SHA-256 `8b379b629aba6c4cd69e299462e7f321d9622384a1511387ee357d642e3fa5e2`, MPS batch 1 |
| 전략 선택 | A/B/C 후보 첫 토큰 softmax의 raw Argmax. 별도 Calibration에서 적합한 `T=1.02307`의 확률을 함께 기록 |
| 생성 | `google/flan-t5-xl@7d6315df2c2fb742f0f5b556879d730926ca9001`, Phase 2의 FP16 및 FP32 projection, MPS, batch 1, greedy, 호출당 최대 200 생성 토큰 |
| 프롬프트 | 공식 Adaptive-RAG `0c88670af8707667eb5c1163151bb5ce61b14acb`의 MuSiQue set 1, Phase 2와 같은 distractor 1, 프롬프트와 완료 예산 6,000토큰 |
| 검색 | Elasticsearch BM25 8.19.9 및 MuSiQue 139,416문단, A=0, B=top 15, C=스텝당 top 6, 누적 최대 문단 15 |
| C 종료 | 원본의 답변 정규식, 빈 생성 또는 10개 추론 문장 한도. 실행 로그에서 검색 1–10회 범위를 검사 |
| 실행 정책 | 분류기 프로세스 종료 후 생성 서비스 로드. Phase 2와 같은 generator warmup·MPS 동기화. 모델 로드와 추론 시간 분리 |

A/B/C의 답변을 각각 실제 생성한다. 별도의 live Argmax 실행은 같은 문항에 대해 선택 전략만 다시 호출한다. 표의 live Argmax 지연은 따로 잰 배치 1 분류 지연과 해당 실행에서 실측한 검색·생성 경로 지연의 합이다. 모델 동시 상주를 피하기 위해 분류기와 생성기의 로딩·워밍업과 모델 전환 시간은 별도로 기록한다. 동일 문항의 고정 전략 결과를 선택한 분석을 추가로 제공하며, 해당 행에는 종단 간 지연을 입력하지 않는다.

검색·생성 호출은 로컬 서비스가 정상 응답한 호출을 집계한다. 검색과 생성의 서비스 시간, 검색·생성 경로의 경과 시간, 토큰 수, 프로세스 RSS, MPS live/driver 샘플, 시스템 Swap과 macOS 압력을 별도로 기록한다. 온도는 macOS ProcessInfo의 thermal state로 샘플링한다. 답변 실패는 EM/F1 0으로 분모에 유지한다. 일시적 생성 전송 오류는 서비스를 확인해 최대 1회 재시도하고 시도 기록을 보관한다.

긴 연속 요청에서 드라이버 할당이 증가하는 경향을 관측했다. 확대 실행 전, 또는 확장 세션에서 문항의 할당 피크가 권장 작업 집합의 90%에 닿은 경우 다음 문항 전에 로컬 생성기만 동일 설정으로 다시 로드하고 워밍업한다. 재로드 시간은 모델 로딩·워밍업 기록으로 분리한다. macOS의 기본 메모리 보호 설정을 사용한다.

## 재현 및 재개

저장소 루트의 `LOCAL_M3_VENV`, `ADAPTIVE_RAG_UPSTREAM`, MPS 모델·Elasticsearch 캐시 설정은 Phase 2/3 환경과 같다. 기본 파일은 이 실측에서 잠근 manifest이며 새 분석용 분할은 별도 파일명을 사용한다. 기존 완료 행은 원자적 JSON 파일로 저장해 중단 후 재개 시 건너뛴다.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PHASE4_RUN="$PWD/.cache-local-m3/phase4_reproduction"
export PHASE4_OUTPUT="$PHASE4_RUN/summary"
./scripts/reproduce_phase4.sh
```

QA 문항 텍스트, 정답과 근거 검색 추적은 Git 제외 로컬 캐시에 보관한다. 공개 파일은 문항 ID, 원본 질문 SHA-256, 답변 생성물, 확률, 평가치와 계측치를 담는다. Phase 5 개발 데이터는 같은 질문에 대한 A/B/C 답변 및 비용, 분류 확률과 live Argmax를 한 레코드로 묶어 로컬에 보존한다.

## 파일럿에서 발견한 상태 재사용 오류

첫 고정 전략 30회와 live B 5회는 완료됐다. 이어서 live IRCoT C 5개 문항이 검색·생성 호출 전에 차단됐다. 공식 IRCoT retriever는 state에서 받은 중첩 문단 리스트에 항목을 추가한다. 파일럿 실행기가 고정 C와 live C에서 같은 reader 예제 객체를 재사용해 빈 문서 목록을 보장하는 검사가 작동했다. 개별 호출 전에 reader 예제를 깊은 복사하도록 실행기를 고쳤다. 기존 성공 35건은 유지했고 실패 5건의 원본 기록과 초기 처리량 표를 분리해 보존했다. [실패한 사전 검사 기록](../results/phase4/attempts/pilot_reader_aliasing/failed_preflight.jsonl) · [초기 파일럿 상태](../results/phase4/attempts/pilot_reader_aliasing/pilot_telemetry_before_fix.json) · [원본 IRCoT 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/commaqa/inference/ircot.py#L483-L498)

차단된 5문항을 같은 전략으로 실제 실행해 모두 완료했다. 수정 후 파일럿 40건의 live Argmax 중앙 지연은 162.9초였고 고정 A/B/C 중앙 지연은 2.2초, 93.0초, 473.6초였다. 압력은 정상 또는 경고였고 열 상태는 정상 또는 보통이었다. 관측 데이터를 바탕으로 남은 추론을 약 4시간 10분으로 추정했다. 새로 워밍업한 생성기로 나머지 20문항을 실행했으며 확대 세션의 실제 벽시계 시간은 2시간 15분이었다. [복구 후 파일럿 계측](../results/phase4/pilot_telemetry.json) · [세션별 계측](../results/phase4/run_summary.json)

## Development 기준선 실측

| 전략 | 실행 완료 | EM | F1 | 평균 지연 초 | 중앙 지연 초 | 평균 검색 | 평균 생성 호출 | 평균 총 생성기 토큰 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A No Retrieval | 30 | 0.1000 | 0.2270 | 1.67 | 1.41 | 0.00 | 1.00 | 533 |
| B Single-step | 30 | 0.0667 | 0.2087 | 70.53 | 64.26 | 1.00 | 1.00 | 5,609 |
| C Multi-step IRCoT | 30 | 0.1333 | 0.2309 | 322.22 | 294.34 | 3.37 | 4.37 | 24,539 |
| Live Argmax | 30 | 0.1333 | 0.2365 | 134.39 | 89.90 | 1.93 | 2.33 | 13,095 |

Live Argmax 전략 분포는 A/B/C **0/18/12**였다. Live Argmax와 고정 C는 개발 30개 중 각각 4개를 EM으로 맞혔다. 이 개발 표본에서 Live Argmax의 평균 지연은 134.39초였고 고정 C는 322.22초였다. 각 문항에서 고정 A/B/C 결과 중 분류기가 고른 답변을 가져온 재사용 평가와 별도의 live Argmax는 30/30에서 생성 답변과 EM/F1이 일치했다. 실측 지연은 별도 live 실행에서만 집계했다. 평균 총 토큰은 생성 호출의 입력·출력 토큰을 질문별로 합산한 평균이다. [전략 및 hop별 집계 CSV](../results/phase4/baseline_summary.csv) · [전략별 성능 그래프](../results/phase4/strategy_quality.png) · [전략별 지연 그래프](../results/phase4/strategy_latency.png)

| Live Argmax | 문항 | EM | F1 | 중앙 지연 초 | 선택 A / B / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2-hop | 10 | 0.2000 | 0.2400 | 89.90 | 0 / 7 / 3 |
| 3-hop | 10 | 0.2000 | 0.3083 | 48.31 | 0 / 7 / 3 |
| 4-hop | 10 | 0.0000 | 0.1611 | 184.64 | 0 / 4 / 6 |

## 안정성 및 Phase 5 입력 확인

최종 120건 전부가 `mps:0`에서 CPU fallback 비활성으로 완료됐고, 최종 실행 내 전송 재시도는 0건이었다. 앞서 차단된 사전 검사 5건은 별도 실패 로그에 남아 있다. 분류기 로드와 워밍업은 3.63초와 0.46초였고, 분류 지연 평균은 문항당 0.137초였다. 생성기를 확대 직전에 재로드하고 확대 중 권장 작업 집합의 91.2%와 90.6%에서 두 번 재로드했다. 두 재로드 및 워밍업의 벽시계 시간은 26.94초, 25.79초였다. 전체 문항에서 드라이버 할당 샘플 최대는 10.80GiB, 시스템 Swap 샘플 범위는 5.23–9.20GiB였다. 문항 앞뒤 열 상태 240개는 정상 75개, 보통 165개였다. 고정 C의 전반 15개와 후반 15개에서 생성 호출당 지연의 문항별 중앙값은 94.89초와 46.83초였다. 문항과 실행 환경이 함께 바뀌므로 재로드만의 효과로 해석하지 않는다. [실행 메타데이터](../results/phase4/run_summary.json) · [질문별 공개 결과 JSONL](../results/phase4/dev_strategy_results.jsonl)

Phase 5용 `.cache-local-m3/phase4/phase5_development_paired_30.jsonl`에 개발 30문항의 정답, 세 고정 전략의 실제 생성·품질·비용, 분류 확률, 별도의 live Argmax 결과가 있다. 같은 캐시의 `dev_strategy_results_full_30.jsonl`은 120행의 전체 추적이다. 공개 파일의 120개 `(질문 ID, 모드)` 쌍과 로컬 Phase 5 데이터의 30개 ID를 manifest와 대조했다. Phase 4에서 QA Test는 **0회 평가**했다. 기존 테스트 20개가 모두 통과했고 로컬 서비스 포트는 해제됐다. [분류 확률 CSV](../results/phase4/classifier_probabilities.csv)
