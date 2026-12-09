# Phase 4.5 Drive 이전 목록

작업 폴더의 `outputs/phase4_5_colab_upload`에 이전할 파일 약 553MiB를 모으고 SHA-256을 확인했다. 폴더 안의 **checkpoints, artifacts, manifests의 내용**을 Drive의 `MyDrive/adaptive-rag-research/` 아래 같은 이름으로 올린다. 어댑터 단독 파일을 올리는 경우 PEFT가 필요로 하는 설정 파일도 같은 폴더에 있어야 한다.

| 대상 위치 | 내용 | 현재 상태 및 사용처 |
| --- | --- | --- |
| `checkpoints/t5-large-lora/` | Phase 3 epoch-03의 safetensors, adapter config, tokenizer 및 provenance | 필수. 어댑터 SHA-256 `8b379b629aba6c4cd69e299462e7f321d9622384a1511387ee357d642e3fa5e2` |
| `artifacts/musique_dev.jsonl` | 원본 MuSiQue raw dev 처리본 | 04와 06의 MuSiQue 문항 로드. manifest가 파일과 개별 질문의 SHA를 검사 |
| `artifacts/musique_v1.0.zip` | 원본 v1.0 전체 corpus 원천 | 03의 MuSiQue 139,416문단 구축. Drive 원본의 다운로드 제한에 대비해 이전 |
| `artifacts/2wiki.zip` | 공식 2Wiki v1 archive | 03의 전체 인덱스, 05 캐시 재현의 별칭, 06의 미관측 질문·평가 별칭 |
| `artifacts/replay.jsonl.gz` | 앞선 main 연구에서 원본 archive로 재현한 54,000행 캐시 | 05 권장. 아래의 검증된 체크섬을 사용 |
| `artifacts/index_snapshots/musique/` | 선택 사항인 ES 8.19.9 전체 MuSiQue 스냅샷, 87,966,509 bytes | Mac에서 새 인덱스로 복원과 검색 일치를 확인. Colab에서 로컬 디스크로 복사 후 복원 |
| `manifests/` | 잠근 10문항 benchmark와 300문항 Live Test, 전송 체크섬 | 두 manifest는 Git 체크아웃에도 있음. 체크섬은 전송 무결성 점검에 사용 |

Replay의 실제 검증 SHA-256은 `327e5c8cbab528029663f98f07db63dd42f33ba4c853ced534e6a29091f4df86`이다. Notebook 05는 이 캐시와 공식 QA 목록을 교차 확인한다. 체크포인트 원본, Phase 4 실제 실행 로그, `main`의 키별 전략 자료와 기존 Notebook은 원래 위치에 보존했다. 원본 Adaptive-RAG의 `data.tar.gz`, `processed_data.tar.gz`, `predictions.tar.gz`는 고정 Git checkout에서 내려받는다. 54,000행 압축 캐시는 Git에서 재생성 가능하다.

전송에서 제외한 자산은 Git 체크아웃에 있는 Phase 3.5/4 공개 결과와 9개의 기존 Notebook, ARM64 Elasticsearch 배포 파일, Mac의 실행 중인 `es-data` 경로, 가상환경, 로컬 Hugging Face weight cache 및 자격 증명이다. 공개 T5/FLAN 가중치는 Colab 로컬에서 고정 리비전으로 내려받는다. 위 553MiB는 원천 zip을 사용하는 기본 이전량이다. 선택 스냅샷까지 올리면 약 84MiB가 추가된다.

Wikipedia `psgs_w100.tsv.gz`는 Colab 로컬에서 내려받는 경로를 준비했다. HotpotQA의 Stanford 공식 URL은 이 Mac에서 연결이 실패했다. 해당 **abstracts** 아카이브의 읽을 수 있는 공식 사본을 확보하면 `artifacts/hotpotqa_abstracts.tar.bz2`로 올린다. 다른 Wikipedia dump 또는 QA gold contexts로 대체하면 이 프로토콜의 Live 방식에서 제외한다. [Adaptive-RAG 원본 다운로드 경로](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/download/raw_data.sh) · [HotpotQA 코퍼스 안내](https://hotpotqa.github.io/wiki-readme.html)
