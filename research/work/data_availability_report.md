# Adaptive-RAG 공개 자료와 offline replay 가능 범위

**직접 확인 · 2026-12-08 KST.** 공식 GitHub의 Raw/Download로 세 파일을 실제 내려받고 SHA-256 및 tar 목록을 검사했다. 내부 JSON/JSONL 및 chain을 읽어 질문 ID와 전략별 coverage를 전수 대조했다. 회원 로그인이나 유료 API는 사용하지 않았다.

| 파일과 raw 다운로드 | 실제 크기(bytes) | SHA-256 | tar 항목 수 (디렉터리 포함) |
|---|---:|---|---:|
| [predictions.tar.gz](https://github.com/starsuzi/Adaptive-RAG/raw/refs/heads/main/predictions.tar.gz) | 22,596,794 | 56f49ead6689ae85020662592bb1ee24aaf73573fa4cb51a8fec56d2b1d987f8 | 1,212 |
| [processed_data.tar.gz](https://github.com/starsuzi/Adaptive-RAG/raw/refs/heads/main/processed_data.tar.gz) | 19,890,027 | 6482d1c567f7a9f169e96f01c1c5c85328026c8c8c88f2116f48482c2a1c7db9 | 19 |
| [data.tar.gz](https://github.com/starsuzi/Adaptive-RAG/raw/refs/heads/main/data.tar.gz) | 20,246,445 | 9c044a3977460040f9cf88128713718f036e551a9571bd4cd7df2861a28c0902 | 29 |

파일별 공개 업로드 commit은 차례대로 [a97a977](https://github.com/starsuzi/Adaptive-RAG/commit/a97a9775c707eb939ad635152dbedfaad301a872), [75aa815](https://github.com/starsuzi/Adaptive-RAG/commit/75aa8158d22a1810403a27c2bdce49f96d0309c1), [150c7c8](https://github.com/starsuzi/Adaptive-RAG/commit/150c7c8ec4b65991ab14d05f1ab0334223b670b2)다. 재현 manifest에서는 받은 SHA와 실제로 실행할 평가 코드의 commit을 별도로 기록한다.

## 구조와 확인 결과

    processed_data/{dataset}/{dev_500_subsampled,test_subsampled}.jsonl
    predictions/{dev_500,test}/{strategy}_{model}_{dataset}____.../
      prediction__...subsampled.json                  # qid -> generated answer
      ground_truth__...subsampled.json                # qid -> answers
      prediction__...subsampled_chains.txt
      evaluation_metrics__...subsampled.json
      official_evaluation_metrics__...subsampled.json
      zero_single_multi_classification__...subsampled.json
      prediction__...subsampled_time_taken.txt
      config__...subsampled.jsonnet
      stepNum.json                                    # test C 전략
    classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/
      binary/..., {flan_t5_xl,flan_t5_xxl,gpt}/silver/{train,valid}.json
      {flan_t5_xl,flan_t5_xxl,gpt}/binary_silver/train.json
      predict.json

| 요청 항목 | 공개 자료에서 확인한 상태 |
|---|---|
| Question ID, Question | question_id/question_text. 응답 dict는 동일 qid 키 사용 |
| Ground Truth | answers_objects의 number/date/spans와 ground_truth JSON. 일부 공식 alias는 별도 raw 자료가 필요 |
| Dataset, Strategy | dataset은 경로에서 얻음. 원본 JSONL 일부는 dataset 필드도 가짐. nor_qa=A, oner_qa=B, ircot_qa=C |
| Generated Answer | prediction__...json에 저장. 파싱 시 문자열·목록 허용, 평가기에서 정규화 |
| F1, EM | run 단위 요약 존재. multi-hop의 official 요약과 전체 generic 요약이 다를 수 있음. single-hop official 요약은 확인한 파일에서 JSON null. 개별 점수는 다시 계산 |
| Accuracy | canonical 개별 필드 없음. 공개 generic/official test 캐시 점검에서 Acc 집계 확인되지 않음. 공식 논문의 포함 일치 규칙은 평가 코드로 재계산할 수 있는 범위와 별도 표기 |
| Retrieval Step | A=0, B=1. C test의 18개 run에 stepNum.json(각 500). chain에서 'Exit? No.' 횟수 +1을 세어 9,000개 전부 일치. C dev 9,000개도 chain ID와 단계 복원. 실제 backend 호출 수/패시지 수와는 단위가 다름 |
| Latency | time_taken 파일 108개. configurable_inference.py가 측정·반올림한 추론 run 총 초. per-query latency 없음. 평균 배치 시간/문항 수는 계산 가능하나 라우팅 결과의 선택적 latency로 사용 불가 |
| Input/Output Tokens | archive에 구조화된 계량 로그 미확인. 답변 문자열만 tokenize하면 전체 prompt, reasoning, 중간 출력, 제공자 billed tokens를 복원할 수 없음 |
| Classifier Prediction | 원본 라우터의 per-query 선택 파일 미확인. predict.json은 3,000개 입력으로 answer가 모두 공란. zero_single_multi_classification은 정답 판정에서 만들어진 silver 신호이며 inference prediction이 아님 |
| Classifier Logits 또는 Probability | archive에 없음. 원본 classifier 코드의 JSON output은 prediction/answer/dataset_name이며 logits는 이 파일에 저장되지 않음 |
| 체크포인트 | repo/README와 archive에서 fine-tuned original T5-large 체크포인트 다운로드 미확인. 안내는 base t5-large에서 각 모델별로 직접 학습하며 local outputs를 참조. 공개 [기본 T5-large](https://huggingface.co/google-t5/t5-large)는 원본 fine-tuned classifier의 대체물이 아니다. |

원본 정보원은 [README](https://github.com/starsuzi/Adaptive-RAG), [evaluate.py](https://github.com/starsuzi/Adaptive-RAG/blob/main/evaluate.py), [evaluate_final_acc.py](https://github.com/starsuzi/Adaptive-RAG/blob/main/evaluate_final_acc.py), [official_evaluation](https://github.com/starsuzi/Adaptive-RAG/tree/main/official_evaluation), [step parser](https://github.com/starsuzi/Adaptive-RAG/blob/main/classifier/preprocess/preprocess_utils.py), [시간 기록 코드](https://github.com/starsuzi/Adaptive-RAG/blob/main/commaqa/inference/configurable_inference.py), [classifier runner](https://github.com/starsuzi/Adaptive-RAG/blob/main/classifier/run_classifier.py), [classifier 출력 소비 코드](https://github.com/starsuzi/Adaptive-RAG/blob/main/classifier/postprocess/predict_complexity_on_classification_results.py)다.

## 질문 수준 검증

- QID 교집합은 두 split × 세 모델 × 여섯 데이터셋 각각 500/500이다. 각 질문은 A/B/C가 있어 총 **54,000 전략 응답**이며, 동일 질문에 전략/모델이 반복되므로 고유 split-question은 6,000개다.
- 동일 데이터셋에서 dev/test의 원본 QID 겹침은 0이다. NFKC, 대소문자, 구두점, 공백을 정규화한 텍스트의 dev/test 교집합도 0이다. dev 내부 중복 정규화 그룹이 1건 있어 새 분할에서 묶는다. 의미상 near-duplicate 전체 검사와 원본 upstream 학습 자료의 중복 부재까지 확인한 것은 아니다.
- classifier silver/valid는 XL 1,350건, XXL 1,415건, GPT 1,431건이며 각 집합 전부의 정규화 질문이 공개 QA test에 있다. 공개 학습 스크립트는 여러 epoch를 해당 validation으로 평가한다. 공개된 최종 checkpoint의 실제 선택 이력은 확인되지 않았다. 역사적 수치를 인용하고 새 실험은 dev 안에서만 모델을 선택한다. [test를 읽는 코드](https://github.com/starsuzi/Adaptive-RAG/blob/main/classifier/preprocess/preprocess_silver_valid.py) · [epoch 루프](https://github.com/starsuzi/Adaptive-RAG/blob/main/classifier/run/run_large_train_xl.sh)
- C test의 캐시 평균은 XL **4.6907**, XXL **2.1330**, GPT **2.8137** step/query로 논문 Table 1의 4.69, 2.13, 2.81에 반올림 일치한다. Generic 요약만 읽으면 XL Always-C EM/F1이 38.30/48.08로 나오며 Table 1의 39.00/48.85와 다르다. 공개 공식 multi-hop 요약과 단일 hop 채점 경로를 먼저 확인해야 한다. 108개 ground_truth 파일의 QID 역시 processed JSONL과 전부 일치했다.

## 확인한 고정 전략 집계

각 데이터셋에서 official EM/F1 요약이 있으면 사용하고 JSON null이면 generic 요약을 사용해 6개 데이터를 동일 가중치로 평균 냈다. 아래 **EM / F1**은 공개 집계로 직접 산출한 값이다. Table 1과 최대 0.005점 수준에서 일치했고 XL A의 F1 21.125는 반올림 경계에 있다. 질문별 재채점 및 Acc 재현은 후속 구현에 남아 있다.

| 저장된 생성기 | Always-A | Always-B | Always-C |
|---|---:|---:|---:|
| FLAN-T5-XL | 14.867 / 21.125 | 34.833 / 44.309 | 39.000 / 48.849 |
| FLAN-T5-XXL | 17.833 / 25.144 | 37.867 / 47.633 | 40.133 / 50.093 |
| GPT-3.5 Turbo Instruct | 35.767 / 48.556 | 34.733 / 46.989 | 38.133 / 50.872 |

## 재현 수준

| 연구 질문 또는 결과 | 가능 범위 |
|---|---|
| 고정 A/B/C, 질문별 rescue/harm, oracle, matched budget | 공개 캐시로 실행 가능. 정답 재채점과 alias 검증이 선행되어야 함 |
| 원본 라우터의 Table 1/2 및 확률 기반 분석 | 인용 가능. 원본 frozen routes/weights를 별도 확보하거나 독립 재학습 전에는 질문별 그대로 재현 불가 |
| 질문별 실제 latency 및 token frontier | 원본 로그로 불가. 현재 장비의 제한된 계측 트랙에서 새로 측정하고 실험 구성 차이 공개 |
| 기타 공개 산출물 | [prompts](https://github.com/starsuzi/Adaptive-RAG/tree/main/prompts), [base_configs](https://github.com/starsuzi/Adaptive-RAG/tree/main/base_configs), 집계 지표, chain, 묶음 시간. 별도 전체 Wikipedia 인덱스는 README의 DPR/IRCoT 자료에서 구축 |

정책 비교는 open-loop offline replay다. 저장한 모델 출력으로 전략을 바꿨을 때 관측한 결과를 재선택할 수 있다. 동일 실행을 반복할 때의 생성 변동, 다른 corpus·retriever, 체인 내부 routing 개입, 온라인 공유 자원 지연은 이 분석 범위를 벗어난다.
