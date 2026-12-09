# Phase 5 연구 방법

## 데이터와 정책 동결

공식 FLAN-T5-XL A/B/C 캐시와 Phase 4.5에서 같은 T5-Large LoRA로 계산한 확률을 `(dataset, question_id)`로 결합한다. Dev 1,707개의 정확한 명단, 보호된 분류기 4개 분할의 해시, 과거 평가 문항 및 프롬프트와의 중복을 점검했다. 정규화 질문 또는 ID가 같은 경우와 검토된 문자 3–5 gram cosine ≥ 0.95 쌍을 점검한다. 과거 QA Test는 이 시점에 ID와 질문 메타데이터만 중복 검사용으로 사용한다. 봉인된 MPS Test 및 CUDA Live의 생성 결과는 동결 과정에 사용하지 않는다.

공식 실버 처리 코드는 각 전략의 정규화 정답 판정 파일에서 A, B, C 순으로 첫 일치 전략을 선택한다. 세 전략 모두 일치하지 않는 문항은 upstream silver가 제외한다. 이번 손실 추정에서 이 문항들을 포함하기 위해 upstream binary inductive bias를 적용했다. 단일 홉의 대체 라벨은 B, 멀티 홉은 C다. 이 라벨은 연구에서 파생한 평가용 라벨이며 라우터의 질문별 입력에 들어가지 않는다. [공식 저장소 고정 리비전](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/preprocess) · [정답 판정 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/evaluate.py)

## 손실, 비용, 라우터

\[
r_i(s)=\max_t F1_i(t)-F1_i(s),\quad L(s,y)=\operatorname{mean}_{i:y_i=y} r_i(s).
\]

행은 A/B/C 전략, 열은 A/B/C 실버 라벨이다. F1이 모두 0이면 모든 regret은 0이고, 세 전략 모두 EM이 0이어도 부분 일치 F1에 차이가 있으면 그 차이를 보존한다. 대각선도 표본 평균이다. 관측 경험행렬은 표본이 없는 열을 결측으로 저장한다. 라우팅용 경험행렬은 그 열에 전략별 pooled Dev regret을 대입한다. Shrinkage는 각 관측 열을 `n_y/(n_y+k)` 비중으로 유지하고 나머지를 pooled Dev regret으로 완화한다. 미관측 열은 동일한 pooled 값이다. 2,000회 라벨별 percentile bootstrap의 관측 열 CI와 라우팅 대체값 CI를 각각 기록하며, 대체값 CI는 A의 클래스 조건부 손실 추정 구간으로 해석할 수 없다.

\[
s^*(q)=\arg\min_s \left[\sum_y P(y\mid q)L(s,y)+\lambda C(s)\right].
\]

기본 posterior는 frozen LoRA raw A/B/C다. 보정 실험에서만 Phase 3.5 Calibration 369문항에서 적합한 `T=1.0230688871567604`를 logits에 적용한다. 동점 우선순위는 A, B, C다. 입력 확률은 유한하고 음이 아니며 합 1에서 허용 편차가 최대 `1e-6`이어야 한다. 0-1 loss와 λ=0의 결과는 Raw Argmax와 일치한다.

라우터에는 해당 CV 적합 폴드 또는 전체 Dev의 전략별 평균 Step을 C의 평균으로 나눈 벡터만 넣는다. Replay 평가에는 선택 후 해당 문항에서 실제로 관측된 캐시 Step을 합산한다. MPS 토큰은 input+output, 지연은 분류기 시간 제외 전략 실행시간이며 MuSiQue Dev 30개에서 각각 따로 계산한다. CUDA로 넘기는 frozen 정책은 Offline Step 벡터를 사용한다.

## Development 비교 및 정책 선택

seed 13370으로 dataset×silver 층화를 고려한 5-fold StratifiedGroupKFold를 사용한다. 동일·유사 질문은 그룹을 묶고 각 폴드의 학습 부분에서 손실과 비용을 다시 추정한다. `k ∈ {10,30,100}`과 `λ ∈ {0,0.001,0.005,0.01,0.02,0.05,0.1,0.2,0.5,1}`을 비교한다. 모든 후보를 문항별 out-of-fold 성능으로 합친 뒤 데이터셋을 같은 비중으로 평균한다. 이는 Dev 정책 선택 성능이며 선택된 점의 추정치는 낙관적일 수 있다.

- Quality는 raw 후보 중 F1 최대, 동점이면 Step 최소를 사용한다.
- Balanced는 raw 경험·shrinkage 후보 중 Argmax 대비 F1 손실이 1%p 이하이고 Step 절감률이 최소 1%인 후보에서 Step을 최소화한다. 동점이면 F1을 우선한다. 조건 충족 후보가 없으면 Argmax로 돌아간다.
- Efficiency는 raw 후보 중 Step 최소, 동점이면 F1 최대를 사용한다.

모든 정책 선택 후 전체 Dev 1,707문항으로 손실과 비용을 다시 적합한다. 평가에 적용하는 정책과 SHA-256을 첫 커밋에 저장한다. 별도 역사 평가 명령은 그 Git commit의 정책 bytes와 현재 SHA-256이 일치해야 동작한다.

## 비교군과 해석

고정 A/B/C, LoRA Raw Argmax, 고정 혼합 기대값, 예산 매칭 무작위, 균일 무작위, 데이터셋 내 posterior 순열, 손실·비용·온도 ablation 및 문항당 사후 최고 F1 Oracle을 비교한다. Oracle F1 동점은 A/B/C 우선순위로 처리한다. Oracle의 EM과 Accuracy는 이렇게 선택된 전략에서 읽는다.

정적 혼합은 Dev에서 Balanced out-of-fold 선택의 평균 예측 비용과 같은 비용을 가진 A/B/C 혼합 중 Dev F1이 가장 높은 비율을 사용한다. 예산 매칭 무작위는 같은 Dev 목표로 A/C 로터리 비율을 계산한 뒤 데이터셋별 정수 할당량을 시드로 순열한다. 역사 Test 결과의 실제 평균 Step은 조건부 realized Step 때문에 달라질 수 있다. 각 ablation에서 Balanced λ를 고정하며 경험손실-only에는 λ=0을 사용한다. 0-1과 λ=0의 동일성은 단위 테스트에서 확인한다.

Offline Accuracy는 원본 정규화 정답 문자열 포함률이다. 모든 전략의 EM/F1에 같은 캐시 스코어러를 사용하고 별칭 지원 프로필의 차이를 보고한다. F1 regret은 선택 전략과 문항별 Oracle 간의 격차다. 구간은 데이터셋별 문항 단위 paired bootstrap 2,000회로 계산한 명목상 95% percentile 구간이며, 정책을 다시 적합하지 않는다. 논문의 Adaptive-RAG를 인용 수치로 제시한다. 현재 Argmax는 Phase 3 LoRA 체크포인트로 독립 학습한 라우터다. [원 논문 Table 1](https://arxiv.org/html/2403.14403v1#S5.T1)

## 재현 명령

저장소 루트에서 고정 upstream checkout에 `ADAPTIVE_RAG_UPSTREAM`을 지정한다. `requirements/strategy.txt`의 NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.6.1과 `requirements/base.txt`의 matplotlib 3.10.9가 검증 환경이다. `PHASE45`에는 기존 Dev/Test export, split audit, posteriors protocol과 JSONL이 있어야 한다. `REPLAY_CACHE`는 Drive 이전 목록의 공식 `replay.jsonl.gz`다.

```bash
python scripts/run_phase5.py freeze --verify-existing --cache "$REPLAY_CACHE" --phase45 "$PHASE45"
python scripts/run_phase5.py evaluate --cache "$REPLAY_CACHE" --phase45 "$PHASE45" \
  --policy-commit c3e3dac5fe502c0be63f8ab1e0e0e03a93ea8c06
python scripts/plot_phase6.py
python -m unittest discover -s tests -v
```
