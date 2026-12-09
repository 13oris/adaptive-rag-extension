# Colab 실행 가이드

Google Colab에서 T4를 선택하고 아래 순서로 셀을 실행한다. 새 Notebook을 열 때 다른 VM이 배정될 수 있다. `/content/adaptive-rag-local/session.json`이 없으면 해당 런타임에서 01부터 다시 설정한다. 완료 결과와 실패 시도는 Drive에서 다시 읽는다. 장치와 Attention 또는 Git SHA를 바꿀 때는 새 출력 폴더를 지정한다.

| 순서 | Notebook | 실행할 셀과 확인할 값 |
| --- | --- | --- |
| 1 | [01 환경 설정](../notebooks/colab/01_environment_setup.ipynb) | 1번 셀에 최종 답변의 40자리 커밋 SHA 입력, GPU 검사 → Drive 연결 → 정확한 checkout → 의존성 설치 → 어댑터 복사와 모델 다운로드 |
| 2 | [02 모델 검증](../notebooks/colab/02_model_validation.ipynb) | 설정 → 분류 10문항 → 동일 긴 입력의 eager/blocked 검증. 각각 FINITE logits, GPU device, 실제 토큰, peak memory와 로드·동기화 지연 확인 |
| 3 | [03 검색 인프라](../notebooks/colab/03_retrieval_setup.ipynb) | MuSiQue를 먼저 build/check. 다른 코퍼스는 해당 회차에 03을 다시 실행. 선택 사항인 snapshot/restore는 같은 8.19.9 버전으로 실행 |
| 4 | [04 실제 벤치마크](../notebooks/colab/04_live_benchmark.ipynb) | 02에서 안전하게 통과한 Attention 고정 → LoRA 분류 10개 및 고정 A/B/C 30회 → 요약. `CU_PER_HOUR`는 계정의 확인값이 있을 때에만 입력 |
| 5 | [05 Offline Replay](../notebooks/colab/05_offline_replay.ipynb) | 입력 캐시 확인 → 없으면 pinned 원본으로 재현 → 고정 LoRA 라우트 추론과 Dev/Test 역할 분리. T4·코퍼스 확보가 늦으면 04보다 먼저 시작할 수 있음 |
| 6 | [06 Live 평가](../notebooks/colab/06_live_evaluation.ipynb) | 통과한 benchmark와 Attention 경로 선택 → 준비된 코퍼스의 데이터셋 하나 또는 Wikipedia 공유 3개 지정 → count 10 → 20 → 50 → 최종 저장 및 서비스 종료 |

## Drive 준비와 중단 복구

1. 먼저 [이전 파일 목록](artifact_transfer_manifest.md)에 맞춰 체크포인트와 입력 파일을 올린다. 동일한 경로에 기존 실험 결과가 있으면 유지한다.
2. 비공개 GitHub 저장소는 읽기 권한이 있는 토큰을 Colab Secrets의 `GITHUB_TOKEN`으로 추가한다. 토큰은 Git fetch의 자식 프로세스 환경에서만 사용한다. 어댑터, 코퍼스 및 재현 코드의 해시를 실행 전 확인한다.
3. `/content/drive/MyDrive/adaptive-rag-research/results` 아래에 실험 결과를 쓴다. 모델, 원천 데이터, Elasticsearch 인덱스와 warmup은 `/content`에서 실행한다. Drive의 계정 잔여 용량은 Drive 저장용량 화면에서 확인한다. FUSE 마운트의 `df` 숫자는 계정 한도로 사용하지 않는다.
4. 런타임이 끊기면 01 → 필요한 코퍼스의 03 → 중단된 Notebook의 실행 셀을 기존 출력 경로로 다시 실행한다. 질문×전략의 완료 파일 우선순위는 저장된 성공 → 재시도 한도 도달 기록 → 미완료다. 시도 파일은 짧은 임시 파일에 쓰고 rename하고, 지연·오류·설정 해시를 기록한다. 한 출력 디렉터리에는 런타임 하나만 쓴다. 최종 CSV와 표를 생성하기 전, 예상 질문×전략 행 수와 성공 수를 확인한다.
5. 지원되는 공식 BM25 인덱스가 없으면 해당 Live 코퍼스를 미실행으로 남기고 05와 이미 끝난 실제 실행을 보고한다. 06 마지막 셀이나 03의 종료 셀은 로컬 Elasticsearch를 중지한다.

MuSiQue 스냅샷을 올렸으면 03의 2번 셀에서 `CORPUS='musique'`, `ACTION='defer_restore'`를 선택하고, 3번 셀에서 `SNAPSHOT_ACTION='restore'`를 실행한다. 복원 결과의 139,416문단과 실제 probe hit를 확인한다. 원천 zip으로 구축할 때에는 2번 셀에서 `ACTION='build'`를 선택한다.

CUDA의 기본은 원본 eager T5이며 장치 배치 또는 NaN 검증에 실패하면 02의 실패 JSON을 남긴다. 같은 원본 조건에서 블록 방식이 안정적으로 통과했으면 그 설정으로 04를 처음부터 독립 폴더에서 실행한다. T4에서는 생성 FP16과 분류 FP32만 사용한다. 비교용 CPU는 FP32이며 CUDA 연구 결과에 합치지 않는다. [T4 공식 사양](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [Colab GPU 및 런타임 한도](https://research.google.com/colaboratory/faq.html)
