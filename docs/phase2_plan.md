# Phase 2 구현 계획

목표는 Apple M3에서 실시간 로컬 검색과 생성으로 Adaptive-RAG 기준선을 확인한 뒤, 같은 질문 복잡도 점수로 Argmax와 Cost-Sensitive Routing의 차이를 측정하는 것이다. 처음에는 T5-Large와 FLAN-T5-XL을 MPS의 FP16 요청 설정으로 순차 실행한다.

1. **로컬 실행 경로 연결.** 원본 `/generate/` 요청·응답 계약을 유지하는 MPS backend를 연결한다. 실제 생성 호출만 허용하도록 결정론 생성 캐시를 우회한다. 단일 로컬 BM25 인스턴스에 소규모 텍스트 corpus부터 올리고 원본 analyzer, mapping, 순위, 검색 로그와 문단 ID를 검증한다.
2. **A/B/C 파이프라인 확인.** 원본 config와 프롬프트에서 zero, single, IRCoT 경로를 작은 qid 세트로 각각 강제 실행한다. 질의, 상위 문단 ID, 프롬프트·실제 토큰 수, 후속 IRCoT 질의, 중지 이유와 생성 답변을 저장한다. 원본 config가 허용하는 토큰 상한과 Phase 1의 짧은 토큰 범위 사이에서 길이를 단계적으로 확대한다.
3. **분류기 고정.** 공식 XL 기반 A/B/C 학습 데이터의 출처와 qid를 잠근다. 현재 확보 경로는 로컬 재학습이다. 소규모 훈련에서 MPS 메모리와 loss를 확인하고, 공식 레시피와 달라지는 옵션을 기록한다. 원본과 같은 첫 디코더 스텝 A/B/C 점수에서 만든 확률 벡터를 저장하고 두 라우터가 공유한다.
4. **누출 방지와 공정 비교.** 동일한 qid, 분류기·생성기 revision과 dtype, corpus·retriever, 프롬프트, IRCoT 중지 조건을 고정한다. Cost-Sensitive Routing의 비용 행렬·가중치는 별도 train/validation에서 결정하고 test 전에 고정한다. 기존 Replay 데이터와 새 live 실행 데이터의 출처와 run ID를 기록한다.
5. **성능·비용 측정.** 같은 질문에 대한 두 라우터의 EM/F1, 검색 횟수, 디코더 생성 토큰, 평균·중앙값·p95 지연, 메모리를 측정한다. 모델 최초 로딩 시간과 상주 상태 지연을 각각 기록한다. 워밍업과 실행 순서를 통제하고 필요 시 쌍체 bootstrap을 사용한다. 결과에는 모델 리비전, Git commit, 데이터 출처 및 실측 로그를 연결한다.

[원본 호환성 및 공개 자료](upstream_compatibility.md) · [모델 실행 가능성](model_feasibility.md)
