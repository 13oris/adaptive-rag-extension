# 연구 질문과 판정 기준

아래 방향성은 **검증 전 가설**이다. 단위는 동일 모델, 동일 질문의 A/B/C 결과 벡터다. $Y_a^M$은 지표 M의 점수, $S_a$는 원본 정의의 단계 수다. 복잡도는 데이터셋 hop proxy, silver priority label, 학습된 hard label, 전체 posterior 중 무엇을 뜻하는지 표마다 명시한다.

| ID | 연구 질문 | 사전 지정 분석과 해석 |
|---|---|---|
| RQ1 | 복잡도는 전략 선택에 충분한가? | hop 및 silver label별 정답 3비트 패턴 8개와 최저 단계 정답 전략을 집계한다. hard-label-only와 posterior-only 정책을 동일 예산에서 질문별 모델과 비교한다. 향상이 있어도 사용한 복잡도 표현에 한정한다. |
| RQ2 | 동일 라벨에서 전략별 성패가 달라지는 이유는? | 라벨×데이터셋×생성기별 정답 패턴·동률·전부 실패·C 비용 분산을 분해한다. 표본의 chain을 두 명이 검토하여 근거 부재, 근거 결합 실패, distractor, 답안 정규화·별칭, 판정 불가를 기록한다. 엔터티 희소성·파라메트릭 기억은 가능한 원인으로 두며 로그만으로 인과를 확정하지 않는다. |
| RQ3 | 적게 검색할 때와 과하게 검색할 때 손실이 비대칭인가? | A↔B, B↔C, A↔C 각각 rescue P(저비용 0, 고비용 1), harm P(저비용 1, 고비용 0), 추가 단계, 조건부 크기 및 표본 수를 보고한다. rescue−harm에 paired CI를 구하고 비용 손실은 별도 열에 둔다. |
| RQ4 | 분류 불확실성이 전략 선택 실패를 예측하는가? | entropy, 1−max posterior, top-two margin으로 chosen-wrong과 avoidable-error를 각각 예측한다. AUROC, AUPRC, risk–coverage를 보고한다. 라벨과 답안 calibration의 Brier, NLL, ECE를 구별한다. |
| RQ5 | 질문별 품질·비용 예측이 더 나은가? | 같은 TF-IDF 입력·같은 예산 하에서 hard-label table, soft posterior table, 질문별 EM heads를 비교한다. C 고정 평균 비용 vs 질문별 비용, EM vs F1 supervision을 ablation한다. C step MAE, 전략별 Brier/NLL, pairwise gain 분별력도 보고한다. |
| RQ6 | 임의 가중치 없이 같은 예산에서 정확도가 향상되는가? | 미리 정한 step/query cap에서 validation으로 정책을 고정한다. 테스트에 대해 EM, F1, Acc, 실행 step, 위반 여부를 공개한다. 예산을 맞춘 질문 무관 혼합을 포함하며 실현 비용도 같이 비교한다. |

## 핵심 통제

Silver A는 A 정답을 보장하지만 B와 C를 구분하지 않는다. 예를 들어 A와 C만 맞는 경우도 A다. Silver B에서 A는 틀리고 B는 맞지만 C 결과는 열려 있다. Silver C는 라벨 정의상 C만 맞는다. 정의가 강제한 셀과 정말 예측해야 할 변동을 구분한다. 전부 실패의 진단 라벨은 none_correct로 두되 원 분류기의 클래스 수는 바꾸지 않는다. chosen-wrong에 전부 실패가 포함되며 avoidable-error에서 해당 사례는 0이다.

같은 질문의 두 응답 차이 $g_i=Y_{i,hi}^{EM}-Y_{i,lo}^{EM}$는 +1, 0, −1 중 하나다. 예측된 이득 점수를 검증에서 구간화하고 테스트에서 관측 (g) 평균과 표본 수를 표기한다. 높게 배정한 질문이 평균적으로 더욱 이득을 보는지 확인한다. C 비용은 질문마다 바뀌므로 같은 route 비율을 동일 비용으로 간주하지 않는다.

## 실패로부터 얻는 결론

큰 oracle gap과 낮은 학습 성능이 함께 나타나면 추가 입력의 가치와 표본 한계를 후속 가설로 남긴다. calibration 개선에도 선택 오류 분별이 그대로면 두 목표가 다르게 움직였다고 보고한다. 데이터셋이나 생성기에 따라 효과 방향이 바뀌면 전체 평균을 보편적 결론으로 쓰지 않는다. 고정 예산에서 단순 혼합을 못 넘으면 음성 결과를 발표하고 test 결과에 맞춘 threshold 재선택을 금지한다.

[실험 프로토콜](experiment_protocol.md) · [구현 명세](implementation_requirements.md)
