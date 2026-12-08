# Phase 2 분류기 상태

**공식 FLAN-T5-XL용 학습 완료 T5-Large 체크포인트는 미확보 상태다.** 고정한 공식 소스 커밋의 README·릴리스와 공개 요청 이슈에서 배포 위치를 확인하지 못했다. Phase 1에서 실행한 `google-t5/t5-large`는 범용 사전학습 가중치다. [공식 Releases](https://github.com/starsuzi/Adaptive-RAG/releases) · [체크포인트 공개 요청](https://github.com/starsuzi/Adaptive-RAG/issues/16) · [Phase 1 분석](upstream_compatibility.md)

| 공식 FLAN-T5-XL용 분류기 데이터 | 행 수 |
| --- | ---: |
| `silver/train.json` | 1,292 |
| `silver/valid.json` | 1,350 |
| `binary_silver/train.json` | 3,692 |

공식 파일은 `data.tar.gz`에 있다. XL 훈련 스크립트는 combined train으로 T5-Large를 훈련하고 Silver valid에서 평가한다. 후속 단계에서는 원본 평가 질문의 결과에서 만들어진 Silver valid를 최종 라우팅 비교 세트와 대조하고, qid·질문 중복을 제외한 고정 분할에서 모델 선택을 수행한다. [공식 아카이브](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/data.tar.gz) · [공식 XL 분류기 훈련 스크립트](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run/run_large_train_xl.sh)

## Phase 2 연결 상태

스모크는 A/B/C를 각각 직접 지정했다. 실측 행에서 분류 확률과 분류 시간은 `null`이며 CSV에서는 빈 칸이다. 분류기 훈련, Argmax 실시간 라우팅, Cost-Sensitive Routing 비교는 이 단계의 미실행 항목이다.

확장 저장소의 `classifier.score_batch`는 원본 평가와 같은 첫 디코더 스텝에서 단일 토큰 A, B, C의 생성 점수를 뽑아 해당 세 값만 FP32 softmax한다. 매핑은 **A = 검색 없음, B = 단일 검색, C = 다단계 검색**이다. 훈련 체크포인트가 준비되면 단일 토큰 매핑, 유한성, 확률 합 1, Argmax를 검증하고 선택된 전략만 이 단계의 live 실행기에 연결한다. Phase 2는 분류와 전략 실행 경계를 분리한 강제 라우팅 재현이다. [확장 분류기 코드](../src/adaptive_rag_extension/classifier.py) · [원본 분류기 추론](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run_classifier.py)
