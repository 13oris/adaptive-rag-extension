# MuSiQue 로컬 실행 구조

```mermaid
flowchart LR
  R["smoke_test.py — A/B/C 강제 선택"] --> C["공식 commaqa 상태 기계"]
  C -->|"B/C의 실제 BM25 질의"| B["127.0.0.1:8000"]
  B --> E["Elasticsearch 127.0.0.1:9200 — 139,416 문단"]
  C -->|"공식 프롬프트로 생성"| L["127.0.0.1:8010"]
  L --> G["FLAN-T5-XL — MPS, 배치 1"]
  C --> O["MuSiQue EM/F1 및 실행 로그"]
```

`smoke_test.py`는 고정한 공식 체크아웃의 `base_configs/`를 Jsonnet으로 평가하고 `commaqa`의 reader, participant와 decomposer를 직접 사용한다. 공식 프롬프트 세트 1, 단일 검색 15개, IRCoT 단계당 6개, 최대 누적 문단 15개, 최대 추론 문장 10개 설정을 사용한다. A는 생성 1회, B는 검색 1회 뒤 생성 1회, C는 중간 추론 문장을 다음 검색에 반영하고 종료 컨트롤러 이후 최종 답변을 생성한다. 질문의 gold 문단을 실행 상태의 초기 문서로 넣는 옵션은 모두 `false`다.

검색 서버는 원본 `UnifiedRetriever`와 `ElasticsearchRetriever`의 질의·중복 제거·점수 순서를 재사용한다. 모델 서버는 Phase 1과 같은 FLAN-T5-XL 리비전 `7d6315df2c2fb742f0f5b556879d730926ca9001`, MPS FP16 요청과 projection FP32 보존을 사용한다. 논리적 입력 예산 6,000, 최대 생성 200, greedy decoding을 적용한다. 길이 1,024를 초과하는 인코더 self-attention은 한 번에 256개 query 위치를 계산하며 그 블록의 각 위치는 모든 key를 본다. 조립한 결과는 원래 인코더의 다음 단계로 전달한다.

실측에서 검색과 생성 요청의 캐시를 우회한다. 서버는 loopback으로만 바인딩하고 전체 데이터·모델 가중치·Elasticsearch 데이터 디렉터리·서비스 로그는 작업 캐시에 저장한다. JSONL에는 모든 실제 호출 순서, 질의, 검색 문단 식별자·점수·해시, 생성 결과, 종료 사유와 실측을 기록한다.

## 설치 및 재현

저장소 루트에서 실행한다. 기존 Phase 1 가상환경이나 공식 체크아웃이 있으면 환경 변수에 해당 절대 경로를 지정한다.

```bash
# 선택 사항
export PYTHON_BIN=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
# export LOCAL_M3_VENV=/absolute/path/to/.venv-local-m3
# export ADAPTIVE_RAG_UPSTREAM=/absolute/path/to/Adaptive-RAG

./scripts/setup_local_phase2.sh
./scripts/start_local_services.sh es
"${LOCAL_M3_VENV:-.venv-local-m3}/bin/python" scripts/prepare_phase2_data.py --index
./scripts/start_local_services.sh retriever
./scripts/start_local_services.sh llm
"${LOCAL_M3_VENV:-.venv-local-m3}/bin/python" scripts/smoke_test.py
./scripts/stop_local_services.sh
```

서비스 시작·중지는 `es`, `retriever`, `llm`, `all` 중 하나를 받는다. 기본 스모크는 공식 세트의 2·3·4-hop 첫 문항을 사용하고 `results/phase2/reproduced/`에 저장한다. 출력 파일이 이미 있으면 `--output /absolute/path/to/new-run`으로 새 경로를 지정한다. `--questions 10`은 후속 소규모 확인에 사용할 수 있다.

7.10.2 비교를 다시 실행하는 경우 생성 서버를 내리고, ES 8 및 검색 API를 켠 상태에서 별도 터미널로 `./scripts/start_phase2_compare_es7.sh`를 실행한다. 19200번이 준비되면 아래 명령으로 두 버전에서 스모크의 실제 검색 요청을 다시 실행한다. 끝나면 7.10.2 터미널을 종료한다.

```bash
"${LOCAL_M3_VENV:-.venv-local-m3}/bin/python" scripts/compare_phase2_bm25.py \
  --smoke results/phase2/smoke_test.jsonl \
  --output results/phase2/reproduced/bm25_version_comparison.json
```

[호환성 변경](upstream_changes.md) · [실측 결과](phase2_reproduction_report.md)
