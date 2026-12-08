# Phase 3 분류기 데이터 감사

공식 Adaptive-RAG `0c88670af8707667eb5c1163151bb5ce61b14acb`의 `classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/`에서 **FLAN-T5-XL** 분류용 데이터를 읽었다. `data.tar.gz` SHA-256은 `9c044a3977460040f9cf88128713718f036e551a9571bd4cd7df2861a28c0902`다. 아래 개수의 순서는 A/B/C이며, 레이블은 각각 no retrieval, single-step, IRCoT다. [공식 데이터](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/data.tar.gz) · [기계 판독 감사](../results/phase3/data_audit.json)

| 데이터셋 | Binary A/B/C | XL Silver train A/B/C | 배포 Binary+Silver A/B/C | 합계 |
| --- | ---: | ---: | ---: | ---: |
| SQuAD | 0 / 400 / 0 | 29 / 130 / 16 | 29 / 530 / 16 | 575 |
| Natural Questions | 0 / 400 / 0 | 67 / 125 / 21 | 67 / 525 / 21 | 613 |
| TriviaQA | 0 / 400 / 0 | 129 / 166 / 14 | 129 / 566 / 14 | 709 |
| MuSiQue | 0 / 0 / 400 | 6 / 70 / 52 | 6 / 70 / 452 | 528 |
| HotpotQA | 0 / 0 / 400 | 80 / 111 / 50 | 80 / 111 / 450 | 641 |
| 2WikiMultiHopQA | 0 / 0 / 400 | 113 / 69 / 44 | 113 / 69 / 444 | 626 |
| 전체 | 0 / 1,200 / 1,200 | 424 / 671 / 197 | 424 / 1,871 / 1,397 | 3,692 |

Silver는 공식 개발 질문에서 XL 세 전략의 답변 결과를 비교하고, 맞힌 전략 중 검색 비용이 낮은 A → B → C 순서로 라벨을 매긴 데이터다. Binary는 각 QA 데이터셋의 단일/다단계 구성 가정을 적용한 400개씩의 학습 샘플이다. 배포된 Binary 집계가 각 개별 파일의 첫 400개를 원본 순서로 연결한 값과 일치함을 확인했다. 원래 개별 Binary 파일 행 수는 SQuAD 78,713, NQ 58,110, TriviaQA 78,785, MuSiQue 19,938, HotpotQA 90,447, 2WikiMultiHopQA 167,454다. 결합 학습 파일은 Binary 집계와 XL Silver 학습 파일의 multiset 합과 일치했다. GPT 및 XL보다 큰 모델의 라벨은 학습 파일 선택에서 제외했다. [Silver 생성 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/preprocess/preprocess_utils.py) · [Binary 준비 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/preprocess/preprocess_binary_train.py)

## 분할과 누출 점검

- 공식 분류 추론 roster와 QA 배포 test는 정규화한 질문과 복합 ID 기준으로 **3,000/3,000개**가 일치했다. 공식 Silver valid **1,350/1,350개**가 이 QA 최종 roster와 겹쳤으므로, 모델 학습·체크포인트 선택·Calibration·별도 분류기 평가에서 제외했다.
- 결합 학습 풀의 결측 또는 잘못된 라벨은 0개였다. QA 최종 roster와 ID·정규화 질문이 정확히 겹친 학습 후보는 0개였다. 학습 후보 안의 동일 라벨 중복 2개를 합쳤고 충돌 라벨로 제외한 그룹은 0개였다.
- 기존 프로젝트의 정규화와 문자 3–5 gram cosine을 재사용했다. 임계값 0.95와 기존 수동 리뷰 판정을 적용한 연결은 2개였고, 이 중 최종 QA 그룹에 연결된 학습 후보 1개를 제거했다. 이 검사는 문구 유사도에 기반한다.
- seed 13370의 `StratifiedGroupKFold`로 데이터셋×라벨을 층화하고, 연결 그룹을 한 분할에 유지했다. 검증용 fold는 0, Calibration은 1, 분류기 평가용 test는 2, 학습은 3–9다. 분할 간 ID·정규화 질문·그룹 교집합은 각 0개였다. 희소한 MuSiQue A는 전체 6개이며, 아래 Validation에서 0개, Calibration에서 1개, Test에서 1개, Train에서 4개다.

| 데이터셋 | Train | Validation | Calibration | 분류기 Test |
| --- | ---: | ---: | ---: | ---: |
| SQuAD | 402 | 58 | 57 | 57 |
| Natural Questions | 428 | 61 | 62 | 62 |
| TriviaQA | 496 | 71 | 71 | 70 |
| MuSiQue | 369 | 52 | 53 | 53 |
| HotpotQA | 448 | 65 | 64 | 64 |
| 2WikiMultiHopQA | 439 | 62 | 62 | 63 |
| 전체 | **2,582** | **369** | **369** | **369** |

스모크의 MuSiQue 3개 질문은 Phase 2와 같은 공식 QA test ID를 사용했다. 훈련·검증·Calibration·분류기 Test와 분리된 QA roster에서 불러왔다. 독립 저장 경로에서 분할 생성을 다시 실행해 네 SHA-256이 모두 일치했다. 훈련 및 평가 코드는 각각 사용하는 분할의 SHA-256을 확인한다. [분할 및 감사 코드](../scripts/prepare_phase3_data.py)
