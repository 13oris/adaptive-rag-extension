# 로컬 모델 실행 가능성

2026-12-08 KST, Apple M3 10코어 GPU, 통합 메모리 16 GiB에서 측정했다. 본 문서의 추론은 공개 safetensors를 로컬에서 읽어 수행했다. [로컬 환경](local_m3_environment.md) · [실측 JSON 디렉터리](../results/local_m3/)

## 모델과 방법

| 모델 | Phase 1 역할 | 공개 가중치 |
| --- | --- | --- |
| T5-Large | 사전학습 span-infilling과 분류기 연산 경로의 메모리 검증 | [google-t5/t5-large 고정 리비전](https://huggingface.co/google-t5/t5-large/tree/150ebc2c4b72291e770f58e6057481c8d2ed331a) |
| FLAN-T5-XL | 원본 계열 답변 생성기 | [google/flan-t5-xl 고정 리비전](https://huggingface.co/google/flan-t5-xl/tree/7d6315df2c2fb742f0f5b556879d730926ca9001) |

배치 1, greedy decoding, 최대 24개 신규 토큰, 입력 truncation 없이 실행했다. 1개 스모크가 성공하면 짧은 질문 10개와 합성 근거·방해 문단이 붙은 512·1,024 토큰 예산의 두 입력으로 확장했다. T5-Large는 원래 사전학습 과제에 맞는 빈칸 프롬프트를, FLAN-T5-XL은 자연어 질문을 사용했다. 각 결과에는 원문 프롬프트, 실제 입력 토큰 수, decoder 시작 토큰을 제외한 출력 토큰 수, 생성 문자열, EOS 도달 여부, NaN·Inf·빈 답변·반복 출력 여부가 있다. 반복은 구두점을 포함한 항목이 8개 이상이고 고유 항목의 비율이 25% 이하인 간단한 점검이다. 예상 정답 포함 여부는 스모크 출력의 참고값이다.

로딩 시간은 캐시 내 모델 파일을 여는 시점부터 모델 준비 및 장치 동기화까지다. 추론 시간은 모델 생성 구간의 장치 동기화를 포함하며 토크나이즈·전송·디코드·JSON 직렬화는 별도다. `mps_live_bytes`는 Tensor 할당, `mps_driver_bytes`는 캐시를 포함한 driver 계측값이다. 기록된 MPS 최대값은 스냅샷 관측치로 커널 내부 순간 피크를 포함하지 않는다. RSS와 MPS 메모리는 통합 메모리 환경에서 합산하지 않는다.

## T5-Large

| 항목 | 실측 |
| --- | --- |
| 장치·배치 | `mps:0`, 배치 1, CPU fallback 비활성 |
| 실제 가중치 정밀도 | FP16 536,341,504개, FP32 201,326,592개 |
| 모델 로딩 | 2.83초, 토크나이저 0.16초 |
| 최초 생성 | 입력 9 / 출력 12 토큰, 1.72초, `Paris The capital of France is Paris .` |
| 짧은 질문 10개 | 생성 중앙값 2.01초, 3/10에서 기대 단어 포함 |
| 긴 문맥 | 497 → 24 토큰 2.22초, 1,009 → 24 토큰 3.69초. 두 결과 모두 `Juniper` 포함 |
| 수치와 품질 | 기록된 logits에서 NaN·Inf 없음. 짧은 출력 5개 반복 표시, 두 긴 출력은 토큰 상한에 도달 |
| MPS 메모리 | 로드 후 live 1.75 GiB. 문제별 샘플 최대 live 2.00 GiB, driver 2.86 GiB. 해제 후 live 0바이트 |

T5-Large의 단독 추론 당시 XL 가중치 다운로드가 백그라운드에서 진행 중이었다. CPU FP32로 비교한 첫 두 입력은 MPS와 생성 토큰 ID가 모두 일치했다. 첫 스텝 상위 5개 토큰의 순서가 같았고 공통 logit 최대 절대 차이는 0.01384, 0.01507이었다. 두 번째 입력에서 두 장치 모두 마침표를 반복했다. 사전학습 T5의 텍스트는 실행·수치 검증에 사용했고 A/B/C의 실제 분류 성능은 검증하지 않았다. [MPS 상세](../results/local_m3/t5-large-fp16.json) · [CPU FP32 상세](../results/local_m3/t5-large-cpu-fp32.json)

첫 실행에서는 전체 가중치가 FP16이어야 한다는 검증 조건이 `wo` 출력 projection의 의도적인 FP32 보존을 차단했다. 해당 모듈에만 FP32를 허용하고, 전체 가중치의 실제 장치·dtype·개수를 검증하도록 수정해 실행했다. FP32 projection도 MPS에 상주했다. [첫 시도 JSON](../results/local_m3/attempts/t5-large-dtype-check.json) · [Transformers T5 코드](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/t5/modeling_t5.py)

## FLAN-T5-XL, FP16 요청

| 항목 | 실측 |
| --- | --- |
| 장치·배치 | `mps:0`, 배치 1, CPU fallback 비활성 |
| 실제 가중치 정밀도 | FP16 2,346,440,704개, FP32 503,316,480개 |
| 모델 로딩 | 18.59초, 토크나이저 0.18초 |
| 최초 생성 | 입력 8 / 출력 3 토큰, 2.66초, `paris` |
| 짧은 질문 10개 | 생성 중앙값 1.21초, 기대 단어 포함 7/10 |
| 긴 문맥 | 501 → 4 토큰 4.92초, 1,013 → 4 토큰 10.67초. 둘 다 `Juniper River` |
| 수치 | 기록된 logits에서 NaN·Inf 없음. 비거나 반복 표시된 출력 없음 |
| MPS 메모리 | 로드 후 live 6.25 GiB. 문제별 샘플 최대 live 6.54 GiB, driver 7.18 GiB. 해제 후 live 0바이트 |

단독 실행과 1,013토큰 입력은 완료했다. 짧은 문항에서 `uranus`(화성), `roger ebert`(햄릿 저자), `68`(7×8)이 관찰됐다. [FLAN-T5-XL FP16 실측](../results/local_m3/flan-t5-xl-fp16.json)

## FLAN-T5-XL, BF16 재검증

| 항목 | 실측 |
| --- | --- |
| 장치·배치 | `mps:0`, 배치 1, CPU fallback 비활성 |
| 실제 가중치 정밀도 | BF16 2,849,757,184개 |
| 모델 로딩 | 24.68초, 토크나이저 0.10초 |
| 최초 생성 | 입력 8 / 출력 3 토큰, 3.10초, `paris` |
| 짧은 질문 10개 | 생성 중앙값 0.33초, 기대 단어 포함 7/10 |
| 긴 문맥 | 501 → 4 토큰 1.29초, 1,013 → 4 토큰 2.54초. 둘 다 `Juniper River` |
| 출력 일치 | 13회 모두 FP16 요청과 같은 생성 토큰 ID. 기록된 logits에서 NaN·Inf 없음 |
| MPS 메모리 | 로드 후 live 6.75 GiB. 문제별 샘플 최대 live 7.03 GiB, driver 8.22 GiB. 해제 후 live 0바이트 |

BF16도 같은 세 문항에서 오답을 냈다. 위 시간은 순서대로 실행한 해당 세션의 관측값이다. FP16과 BF16의 성능 차이를 추정하려면 커널 워밍업, 파일 캐시, 호스트 부하를 통제한 비교가 필요하다. [FLAN-T5-XL BF16 실측](../results/local_m3/flan-t5-xl-bf16.json)

## FLAN-T5-XL CPU FP32 대조

첫 스모크와 세 오답 문항을 같은 프롬프트로 CPU FP32에서 실행했다. 네 입력 모두 CPU FP32, MPS FP16 요청 및 MPS BF16의 생성 토큰 ID가 같았다. 화성·햄릿·곱셈 문항의 오답은 세 조건에서 공통으로 재현됐다. CPU 대비 첫 스텝 상위 5개에 공통으로 포함된 토큰의 최대 logit 절대 차이는 FP16 요청에서 0.00980, BF16에서 0.04875였다. 상위 5개 토큰의 순서는 FP16 요청에서 4/4, BF16에서 3/4 일치했다. [FLAN-T5-XL CPU FP32 실측](../results/local_m3/flan-t5-xl-cpu-fp32.json)

## 순차 실행과 동시 상주

순차 실행에서는 T5-Large에서 기존 확장의 A/B/C 첫 토큰 점수 및 teacher-forced 진단 경로를 호출하고, 같은 프로세스에서 T5를 해제한 뒤 FLAN-T5-XL을 로드해 응답을 생성했다. 이 분류기 경로의 입력은 사전학습 T5-Large이며, 계산 경로와 메모리 실측에만 사용했다. FP16·BF16 XL 구성 모두 각 모델 해제 후 MPS live 메모리는 0바이트였다.

| XL 설정 | 순차 모델 로드 후 live (T5 → XL) | 동시 상주 live / driver | 두 모델 추론 직후 live / driver | 동시 테스트 중 최대 샘플 Swap |
| --- | ---: | ---: | ---: | ---: |
| FP16 요청 | 1.75 → 6.25 GiB | 7.99 / 8.88 GiB | 7.99 / 8.91 GiB | 7.58 GiB |
| BF16 요청 | 1.75 → 6.75 GiB | 8.49 / 8.94 GiB | 8.49 / 8.97 GiB | 7.34 GiB |

동시에 올린 상태에서 질문 1개씩 처리했고, 모두 내린 뒤 MPS live 0바이트를 기록했다. 두 동시 상주 세션 모두 추론 직후 macOS `memory_pressure -Q`의 free percentage가 22%였다. Swap은 실험 전부터 사용 중인 전체 시스템 스냅샷이다. [순차 FP16](../results/local_m3/sequential.json) · [동시 FP16](../results/local_m3/coresident.json) · [순차 BF16 XL](../results/local_m3/sequential-xl-bf16.json) · [동시 BF16 XL](../results/local_m3/coresident-xl-bf16.json)

## 반복 실행 안정성

FP16 XL은 실제 입력 1,013토큰을 300.55초 동안 117회 생성했다. 답변은 매번 `Juniper River`였고 추론 중앙값은 2.46초였다. 반복 중 live 스냅샷은 6.510–6.514 GiB, driver는 7.165 GiB였다. 호스트 free percentage는 샘플에서 30–33%였고, 반복 시작과 끝의 Swap은 약 6.06 → 5.58 GiB였다. 초기 워밍업 이후 계측 구간에서 메모리의 지속적인 증가를 관찰하지 못했다. 실제 시간과 두 메모리 수치는 JSON의 단계별 샘플에서 확인할 수 있다. [FP16 반복 실행](../results/local_m3/stress.json)

BF16 XL은 같은 입력을 300.48초 동안 117회 생성했다. 출력은 모두 `Juniper River`였고 추론 중앙값은 2.55초였다. 반복 중 live 스냅샷은 6.995–6.999 GiB, driver는 8.210 GiB였다. 호스트 free percentage는 21–27%, Swap은 약 6.27 → 5.32 GiB였다. 두 정밀도 모두 반복에서 기록된 logits의 NaN·Inf 0건, 최종 해제 뒤 MPS live 0바이트였다. [BF16 반복 실행](../results/local_m3/stress-xl-bf16.json)

## 16 GiB 기본 구성

Phase 2의 시작 구성은 **T5-Large 분류기 계열과 FLAN-T5-XL, 두 모델 모두 MPS의 FP16 요청 및 Transformers 기본 FP32 projection 유지**다. 공식 분류기 체크포인트를 확보하지 못했으므로 공식 학습 데이터에서 재학습한 분류기 가중치를 별도로 고정해야 한다. 측정된 동시 상주는 단문 실증이며, 백그라운드 Swap이 있고 추론 후 호스트 free percentage는 22%였다. Elasticsearch에 메모리를 남기도록 첫 로컬 실험에서는 분류기와 생성기의 순차 실행을 기본값으로 사용한다. XL의 두 정밀도가 동일한 토큰을 생성한 스모크에서 FP16 요청의 관측 MPS 메모리가 더 낮았다. 사용 가능했던 XL을 유지했다.

합성 근거를 직접 붙인 스모크의 FLAN-T5-XL 최대 입력은 1,013토큰이었다. 원본의 6,000토큰 설정, 실시간 검색 및 Elasticsearch를 함께 띄운 메모리, 공식 QA와 분류기 정확도는 Phase 2 검증 항목이다. [공식 체크포인트 및 학습 데이터](upstream_compatibility.md) · [Phase 2 계획](phase2_plan.md)
