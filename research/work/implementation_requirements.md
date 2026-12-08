# Adaptive-RAG offline replay 구현 명세

**범위.** CPU에서 원본 캐시를 읽어 QA 라우터를 구현하는 명세다. 원본 검색/생성기를 실행할 필요가 없다. 3개 생성 모델을 각각 독립적으로 적합하며 동일 질문 split을 사용한다. 첫 실행은 flan_t5_xl. Python 3.11 또는 3.12, numpy, pandas/pyarrow, scipy, scikit-learn, pytest를 버전 잠금한다. 원본 scorer에 필요한 ftfy, jsonlines 등의 버전도 별도 잠금한다.

## 저장소와 산출물

    adaptive-rag-replay/
      pyproject.toml
      configs/{main.yaml,raw_manifest.yaml}
      vendor/adaptive_rag/       # 평가 모듈과 라이선스, 소스 commit 명시
      data/raw/                 # 공개 archive 원본, gitignore
      data/derived/             # Parquet, split/audit manifest, gitignore
      src/rag_replay/{audit,ingest,splits,metrics,features,fit,policy,oracle,report,cli}.py
      tests/{test_ingest,test_splits,test_metrics,test_policy,test_oracle,test_leakage}.py
      runs/<run_id>/{lock.json,audit.json,decisions.parquet,metrics.csv,frontier.csv,figures/}

Mac에서 로컬 작업하고 원본·파생 데이터는 Git에 올리지 않는다. Colab을 쓸 때 데이터와 checkpoints는 Drive에 보관하고 활성 런타임의 로컬 디스크에 복사해 읽는다. 요청된 문서는 기획·명세 산출물이며 여기의 CLI는 구현할 인터페이스다.

## 입력과 데이터 계약

| 테이블 | 키와 필수 열 |
|---|---|
| query | (dataset, question_id), raw_split, question_text, normalized_question_hash, group_id, assigned_split |
| reference | query 키, gold_objects, gold_strings, alias_source, scorer_version. 원본 answers_objects 및 필요 시 raw evaluator 자료 |
| replay_arm | query 키 + model + strategy enum A/B/C, prediction_raw (JSON str/list), prediction_clean, EM float [0,1], F1 float [0,1], accuracy float [0,1], retrieval_steps int, step_source, source_member, scoring_version |
| runtime_batch | model, raw_split, dataset, strategy, total_seconds int, n_queries, run_provenance |
| optional_timing | query 키 + model + strategy + hardware + trial, retrieval_ms, generation_ms, router_ms, total_ms, input_tokens, output_tokens, tokenizer_id, run_provenance |
| route | query 키 + model + policy_id + budget, selected_strategy 또는 expected mixture의 A/B/C 확률, predicted_quality_A/B/C, predicted_steps_A/B/C, router_ms nullable |
| score_summary | model, split, dataset 또는 macro/micro, budget, policy, n, EM, F1, Acc, steps, EM_regret, budget_regret nullable, budget_violation, uncertainty intervals |

1. raw manifest에 URL, SHA-256, 압축 bytes, 저장소 commit 및 다운로드 날짜를 기록한다. tarfile로 필요한 regular member만 streaming하며 절대 경로, 부모 경로, symlink, 중복 member를 거부한다. JSON loader에서 duplicate key를 에러로 처리한다. 원본 파일을 실행하지 않는다. 타임 로그는 숫자 하나로 읽는다.
2. processed JSONL의 question_id와 question_text를 읽고, dataset은 경로에서 결정하며 데이터 내부 dataset이 있으면 교차 확인한다. prediction은 split/dataset/model/strategy별 exact basename으로 qid→답안을 읽는다. 접미사 config, ground_truth, silver 결과를 prediction으로 받지 않는다. 경로 split dev_500/test와 prediction suffix dev_500_subsampled/test_subsampled를 명시 대응한다. expected grid는 split 2 × model 3 × dataset 6 × 전략 3, 각 500개. 모호한 config나 빠진/초과 qid, 두 gold source의 불일치는 audit로 내고 run을 중단해 원인을 해결한다. 처음부터 문자열 qid로 유지하고 행 순서를 사용한 join을 금지한다.
3. A=0, B=1. C: question ID가 첫 줄인 빈 줄 구분 chain 블록마다 고정 문자열 'Exit? No.' 발생 수 + 1. header를 gold의 qid 목록과 대조하고 빠짐/중복을 거부한다. test에서는 per-run stepNum.json과 전수 대조한다. 계산값은 검색과 생성 단계 정의로 기록한다. 호출 수 계측은 별도 열이다.
4. dataset-specific 공식 scorer의 preprocessing, normalization, alias 처리, predicted list 취급 및 CoT 추출 순서를 고정한다. evaluate.py 및 evaluate_final_acc.py의 경로 차이를 확인하고 pinned official_evaluation 함수에 per-item wrapper를 둔다. HotpotQA·2Wiki·MuSiQue의 official EM/F1을 공개 집계와 비교하고 단일 hop은 같은 공개 generic scorer로 시작한다. published Table과 불일치 시 raw alias 또는 alternate scorer가 필요한지 train/validation 또는 역사적 집계로 진단한다. 같은 frozen scorer로 전 정책을 평가한다. 공식 구현이 일부 Acc를 지원하지 않으면 원본 포함 규칙을 확인한 dataset만 official Acc로 표시하고, 공통 normalized containment 보조지표를 명시한다. 2Wiki alias IDs나 raw reference가 필요한 경로는 공식 링크에서 내려받아 hash를 기록한다. 없으면 그 셀/트랙을 N/A로 처리하고 동일 평가 subset을 유지한다.
5. split에서 NFKC, casefold, 구두점 정리, 공백 통일로 질문 fingerprint를 만들고 dataset 경계를 넘어 같은 질문을 union한다. 모든 구성원은 같은 split. dev/test 겹침은 dev drop. near duplicate는 문자 n-gram 후보를 검토하고 split lock에 반영한다. sklearn StratifiedGroupKFold 5-fold 중 첫 fold를 validation으로 사용한다. 데이터셋 균형을 목표로 하며 그룹 때문에 400/100이 정확히 맞지 않을 수 있다. 테스트 목표와 통계는 별도 평가 경로에만 노출한다.

## 적합과 선택

**공통 입력 $x_i$.** 질문 word 1–2 gram, char 3–5 gram TF-IDF 각 max 20,000 features 및 길이, 의문사/비교 접속 패턴의 sparse 입력. vectorizer/scaler는 train-only. OOV와 빈 질문도 변환 가능해야 한다. 두 정책군에 같은 feature space 및 question-only 제한을 적용한다.

**복잡도 baseline.** train에서 공개 silver file의 label provenance를 재현용 sanity check로 사용하되, 주 비교 라벨은 같은 EM scorer 기준 첫 정답 전략 $t$를 사용한다. all-wrong은 single-hop=B, multi-hop=C. classifier input에는 dataset을 넣지 않는다. 모델은 multinomial logistic regression, C regularization grid {0.1, 1, 10}; validation NLL로 선택한다. 모델 고정 후 $p_k=\operatorname{softmax}(z/T)_k$, validation NLL을 최소화하는 T∈[0.05,20]을 구하고 T=1과 비교한다. 이 로컬 모델은 원본 checkpoint가 아니다. 선택 사항 T5-large 재학습 시 train/validation을 새로 분리하고 클래스 verbalizer A/B/C의 teacher-forced sequence log likelihood(종료 토큰 포함)를 3-way 정규화한다. generate 점수 자체를 posterior로 부르지 않는다. 원본은 seq2seq 생성 라벨을 저장하는 코드다.

**Method A.** Train에 대해 클래스 t와 전략 a의 $\hat R_{ta}=\mathbb{E}[1-Y_a^{EM}\mid t]$, $\hat C_{ta}=\mathbb{E}[S_a\mid t]$를 계산한다. 셀이 희소하면 전략별 전역 평균 10개 분량으로 수축한다. 예상 품질 $u_a=1-\sum_k p_k\hat R_{ka}$, 예상 단계 $c_a=\sum_k p_k\hat C_{ka}$. 추가 분석용 비대칭 regret 행렬은 $\mathbb{E}[\max_bY_b^{EM}-Y_a^{EM}\mid t]$. 표본별 max 항은 전략 간 공통이므로 최적 선택을 바꾸지 않는다. Hard 버전은 p를 argmax one-hot으로 치환한다. 단순 비용 민감 baseline은 $u_a-\lambda c_a$에서 미리 고정한 후보 $\lambda$를 validation cap으로 고른다. 예시 계수 0.05의 해석은 step 한 번에 대한 기대 EM 0.05이며, 사용자 가치에 대한 실측치가 아니다. 고정 0.05와 validation 선택 결과를 둘 다 부록에 둔다. 대칭 손실 통제는 $R_{ta}=1[t\ne a]$를 써서, 원래의 QA 손실 행렬을 썼을 때의 변화와 구별한다.

**Method B.** 각 a별 logistic regression으로 $u_a=P(Y_a^{EM}=1\mid x)$를 추정한다. 이진 목표가 한 클래스면 Laplace-smoothed constant. C 단계는 Ridge(sparse solver lsqr)로 회귀하고 train min/max로 clip한다. A/B 비용 정확히 0/1. λ를 고정하기 전 validation 공통 설정에서 EM 모델은 validation 평균 NLL, 비용 모델은 MAE로 각각 정한다. Ridge alpha {0.1,1,10}. F1 ablation은 [0,1]에 clip한 Ridge 회귀를 쓰고 평가 EM 유지. 승격 이득 보고에는 $u_{hi}-u_{lo}$를 사용한다. Optional posterior+text 모델은 train OOF 확률만 사용한다.

**MBA-RAG-style 대조군.** 각 사전 λ 후보에서 관측 EM−λ·step을 train의 세 arm별 Ridge 회귀로 학습한다. 세 후보 중 예상 reward 최대 전략을 선택한다. λ 후보는 공통 log-grid와 Always-A로 구성하고 validation에서 고정한다. reward 모델 alpha는 1로 사전 고정한다. 공식 ε-greedy 및 DistilBERT 모델의 별도 재현 결과로 표기하지 않는다. Multi-label argmax는 Method B의 EM 확률을 그대로 비교하여 가장 큰 전략을 고른다.

**Method C.** 각 예산 $B$에 대해 $\mathbb{E}[Y_{\pi(x)}^{EM}]$를 최대화하고 $\mathbb{E}[S_{\pi(x)}]\le B$를 요구한다. $\pi_\lambda(x)=\arg\max_a\{u_a(x)-\lambda c_a(x)\}$ 후보를 생성한다. grid에 $\lambda=0$, 10의 거듭제곱 단위 log-space 121개(1e−4~10), $\lambda=\infty$인 Always-A를 포함한다. 동률은 낮은 predicted step, A→B→C 순. validation 실현 비용이 B 이하인 후보 중 실현 EM 최대를 고른다. 인접 운영점의 convex mixture는 보조 결과로 validation에서만 확률을 고정한다. $\lambda$는 제약의 shadow price이며 실시간 SLA 보장이 아니다. 자료 차이로 시험의 cap을 넘는 것은 protocol에 따라 표시한다.

**혼합 및 oracle.** 질문 무관 혼합은 3개 확률 $w_a\ge 0,\ \sum_a w_a=1$에서 validation 평균 step 비용의 $w$ 가중합이 B 이하인 $w^\top \bar Y$를 최대화한다. 단일 전략과 두 전략의 제약 경계 조합을 열거한다. 테스트에 $w$를 그대로 적용해 기대 비용·점수 및 paired CI를 계산한다. 정수 step 예산 oracle은 질문당 하나를 고르는 multiple-choice knapsack DP 또는 EM 전용 동치 구현으로 구한다. EM 전용 shortcut은 정답을 얻는 데 필요한 최소 C/B/A 비용을 질문별로 구한 뒤 오름차순으로 예산까지 맞히는 방식이다. 정답이 없는 질문은 A, 비용 동률은 fixed order. $\lfloor nB\rfloor$ 비용을 정확히 사용 한도로 적용한다. 비제약 oracle은 가장 높은 EM, 이어 최저 step. 기대 혼합 결과의 budget regret에는 fractional oracle을 사용한다. 최소 정답 비용 순으로 배정하고 남은 비용으로 다음 정답의 가능한 비율만 배정한다. 실현 비용과 hard routing은 정수 oracle을 사용한다. F1 oracle은 EM 상한과 별도로 계산한다.

**검정·출력.** detect leakage tests를 통과한 frozen route와 outcomes의 join으로만 시험한다. 질문별 차이를 paired bootstrap한다. report는 protocol의 CI·calibration·failure breakdown과 서술적 Pareto 점을 만든다. run lock에는 input hashes, split hashes, ablations, candidate grid, 추론 피처 allowlist, scorer, 패키지, random seed, 학습/선택 시간과 test access timestamp를 기록한다.

## 실행 인터페이스와 인수 테스트

    python -m rag_replay audit --config configs/main.yaml --input data/raw
    python -m rag_replay ingest --config configs/main.yaml
    python -m rag_replay split --seed 42
    python -m rag_replay fit --model flan_t5_xl --train train --val validation
    python -m rag_replay freeze --model flan_t5_xl
    python -m rag_replay route --model flan_t5_xl --split test
    python -m rag_replay score --model flan_t5_xl --split test --frozen
    python -m rag_replay report --model flan_t5_xl
    pytest -q

- archived 108 파일 grid와 54,000 전략행 검증. 역순 파일, 임의 행 순서에도 결과 동일. 누락/중복 qid, invalid JSON 대신 빈 variable_replacements 파일, 예외 list 답안 처리. 필요하지 않은 metadata JSON 파싱으로 ingest를 깨지 않는다.
- test 일부를 train으로 넣은 fixture, normalized 동일 질문의 cross-dataset fixture, test gold를 임의로 바꾼 fixture로 누수 검증. 마지막 예에서 route는 동일하고 score만 달라야 한다.
- scorer fixture는 기사·구두점, 빈 답안, yes/no/noanswer, 복수 alias, list, CoT extraction 검증. 공식 캐시가 있는 같은 split/model/strategy에서 dataset별 EM과 F1을 archive rounding 오차 범위에서 확인하고 사유 없는 불일치에는 실패한다.
- chain fixture는 선행 빈 줄, 마지막 newline 유무, 정확한 종료 토큰, 중복 qid 검증. C test 단계 수 9,000건 cross-check. total time 단위와 token N/A 유지.
- $\lambda$ 극단, 확률합, 동률, all-wrong, 0 cap, 테스트 budget 초과를 검증한다. 작은 예제에서 exhaustive oracle 일치, 최적 EM 단조성, oracle 대비 음수 regret 금지(동일 제약·정수/기대 구분을 적용한 feasible 정책 한정). 항상 전략은 router cost 0. SHA 재현과 결과 메타데이터 확인.

[공개 데이터 상태](data_availability_report.md) · [실험 프로토콜](experiment_protocol.md)
