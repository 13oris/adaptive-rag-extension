# 독창성 평가와 연구 기여의 범위

**판정.** 기존의 Cost-Sensitive Strategy Selection 제안은 독립적인 방법론 기여로는 부족하다. MBA-RAG는 동일한 Adaptive-RAG의 A/B/C에서 단일 라벨의 결함을 직접 제기하고, 정답−step 보상과 multi-label classifier를 비교했다. Know Before You Fetch는 명시적 평균 retrieval budget, 단순 혼합 기준선, 구제·훼손 및 깊이 선택의 분해를 이미 평가했다. 두 논문을 중심 비교로 삼아야 한다. [MBA-RAG](https://aclanthology.org/2025.coling-main.218/) · [Know Before You Fetch 개정 PDF](https://borowiecki.dev/pdf/2606.29959)

| 주장 후보 | 판정 | 기존 증거 및 남는 범위 |
|---|---|---|
| 정답과 비용을 함께 고려하는 최초 Adaptive-RAG | 철회 | MBA-RAG의 실제 정오−λ·step 및 CA-RAG의 품질·token·latency 점수 |
| 모든 전략의 정답을 학습하는 최초 연구 | 철회 | MBA-RAG 부록의 multi-label supervision. v2 RAGRouter-Bench의 다전략 성능/비용 기록 |
| 불확실성을 쓰면 더 강력한 라우팅 | 검증 가설 | ACL 2025 AdaRAGUE와 Know Before You Fetch 등이 이미 비교. 여기서는 classifier posterior가 avoidable routing error를 예측하는지 측정 |
| 같은 예산으로 비교 또는 비용-품질 곡선이 새로운 방법 | 철회 | Know Before You Fetch의 동일 cap·혼합 기준선, RAGRouter-Bench와 RouteLLM 등의 trade-off |
| 질문 복잡도만으로 모든 전략 선택에 충분한가 | 좁은 실증 질문 | 데이터셋 hop vs silver vs hard vs posterior를 동일 정책에 넣고 residual heterogeneity 및 예산 성능을 직접 연결 |
| 품질과 단계 비용의 분리 예측 | 좁은 설계 차이 | 기대 품질·비용 예측 자체는 CA-RAG 등의 선행이 있다. 같은 frozen A/B/C에서 reward 직접 회귀와 별도 head의 차이를 테스트 |
| 실험 artifact와 원본 검증 셋 누수 점검 | 재현·검증 기여 | 공개 저장소의 test-derived validation을 문서화하고 신규 모델 선택에 독립 dev validation을 사용. 원 저자의 최종 체크포인트 선택 과정은 미확인 |

## 기말 프로젝트에서 주장할 수 있는 기여

1. 동일한 공개 질문·생성기·검색 파이프라인에서 A/B/C의 관측 결과 벡터를 구성하고, 정답 포함 관계와 추가 단계를 데이터셋별로 측정한다. 분류기의 정확도와 그 오류가 유발한 QA 손실을 따로 보여준다.
2. 공통 TF-IDF 표현과 고정 scorer에서 hard label, full posterior, multi-label, reward regression, separate quality/cost prediction을 비교한다. 단순 혼합과 budgeted oracle로 ‘학습 시스템이 어떤 질문에 자원을 써야 하는지 실제로 예측하는가’를 검증한다.
3. 검증에서 고정한 cap과 test 실현 비용을 공개하고, 사전 지정한 검정·음성 결과·실패 유형을 포함한다. 응답 캐시와 스텝 재구성까지 공개하되 원본 공개 데이터의 라이선스와 파일 위치를 명시한다.

## 선행과의 정면 비교

MBA-RAG와 문장 수준 주장이 겹친다. 논문의 숫자는 역사적 비교로 인용하고, 같은 데이터와 입력의 paired 비교에는 **MBA-RAG-style reward regression, full-information replay**를 포함한다. 이 대조군은 모든 arm 결과를 알고 있으므로 ε-greedy 학습 예산을 요구하지 않는다. 공식 MBA-RAG checkpoint/encoder 재현과는 별도 명칭을 사용한다. 이어 A/B/C 전략 정답 확률의 argmax만 사용하는 multi-label control을 추가해 step 추정을 넣을 때만 달라지는 부분을 보인다.

Know Before You Fetch는 scalar closed-book confidence가 첫 retrieval 할당에는 도움이 되지만 깊은 retrieval의 상대 이득 신호로는 약할 수 있다고 보고했다. 여기서는 A→B와 B→C에서 같은 현상이 재현되는지, 여러 단계가 필요한 C의 질문별 비용을 예측해 개선할 수 있는지 본다. group-level sample CIs와 테스트 예산 초과를 공개한다.

**결과별 발표 문구.** 제안 방법이 사전 기준을 통과하면 ‘이 고정 캐시와 평균 step 예산에서 질문별 supervision으로 matched-budget EM이 개선됐다’고 말한다. mixture만 이기고 posterior/reward regression 개선이 없으면 ‘질문 신호는 유용했고 head 분리의 추가 이득은 확인되지 않았다’고 말한다. 그 외에는 이질성과 예측 실패를 기록한다. 온라인 서비스 전체 비용, 일반적 비대칭, 새 알고리즘 최초를 주장할 근거는 이 실험에서 나오지 않는다.

[문헌 검토](literature_review.md) · [실험 프로토콜](experiment_protocol.md)
