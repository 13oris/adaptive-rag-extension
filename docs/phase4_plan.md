# Phase 4 라우팅 비교 계획

1. **분류기와 라우팅 입력을 고정한다.** Phase 3 선택 어댑터 digest, base/tokenizer 리비전, A/B/C 토큰 ID 및 원본 세 후보 softmax 계약을 고정한다. 모든 전략 선택기에 동일한 질문과 동일한 raw 확률을 공급한다. Calibration을 사용할 경우 두 정책에 같은 변환을 적용하고 잠근다.
2. **Calibration과 비용 추정을 분리한다.** 보정은 보관한 독립 Calibration 분할에서만 수행한다. 손실과 비용의 추정은 별도 개발 질문의 실제 세 전략 결과와 프로파일링을 사용한다. 공식 QA test와 분류기 holdout을 이 작업에 사용하지 않는다.
3. **실시간 Argmax와 비용 기반 정책을 비교한다.** FLAN-T5-XL 리비전, MPS FP16 및 FP32 projection, Elasticsearch 인덱스 버전, 프롬프트 세트 및 IRCoT 종료 규칙을 양쪽에 고정한다. 요청별로 선택 전략 하나만 실행하고 예측, 실제 BM25 호출 수, 공식 Step, LLM 호출 수, 생성 토큰과 지연을 기록한다.
4. **비교 전 프로토콜을 잠근다.** 개발에서 정책 파라미터와 비용 가중치를 먼저 고정한다. 이미 결과를 확인한 MuSiQue 스모크 3개는 동작 검증으로 표시한다. 공식 QA test의 나머지 비교 roster는 잠근 정책의 쌍체 평가에 사용한다. EM/F1과 비용을 같은 문항에서 측정하고 분류기 로딩·생성기 로딩과 워밍업을 별도로 보고한다.
5. **정책별 전략 빈도를 보고한다.** Phase 3 분류기 Test에서 Argmax가 A를 선택한 문항은 0개였다. 두 정책의 전체 지표와 함께 A/B/C 선택 빈도 및 전략이 바뀐 동일 문항의 결과를 기록한다.

[데이터 감사](classifier_data_audit.md) · [학습 설정](classifier_training_config.md)
