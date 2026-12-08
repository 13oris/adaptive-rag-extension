# MacBook Air M3 로컬 환경

2026-12-08 KST 실제 장치에서 확인했다. 아래 JSON에 사용한 명령, 종료 코드, PyTorch 실행 설정과 메모리 샘플이 있다. [MPS 실측 JSON](../results/local_m3/mps.json)

| 항목 | 관측값 | 확인 명령 |
| --- | --- | --- |
| macOS | 27.2.1, 빌드 26B131 | `sw_vers` |
| 장치 및 CPU | `Mac15,13`, Apple M3, ARM64, 물리/논리 각각 8코어, 성능 4 + 효율 4 | `uname -m`, `sysctl hw.model hw.physicalcpu hw.logicalcpu hw.perflevel{0,1}.physicalcpu` |
| GPU | Apple M3 내장 10코어, Metal 지원 | `system_profiler SPDisplaysDataType` |
| 통합 메모리 | 17,179,869,184바이트 (16 GiB) | `sysctl hw.memsize` |
| 내부 SSD | APFS 컨테이너 494.4 GB (460 GiB), 최초 상세 확인 시 66.6 GB 여유 (약 62 GiB) | `diskutil info /System/Volumes/Data`, `df -h /System/Volumes/Data` |
| Python | 기본 `python3`는 3.14.3 ARM64, 재현 환경은 python.org Python 3.12.6 ARM64 실행 | `python3 -c 'import platform,sys; print(platform.machine(),sys.version)'` |
| Homebrew | 5.1.15, `/opt/homebrew/bin/brew` | `command -v brew`, `brew --version` |
| Git | Apple Git 2.39.5 | `git --version` |

작업 폴더는 처음에 `work/`와 `outputs/`만 있었다. 원격 HEAD와 일치하는 기존 연구 체크아웃의 깨끗한 `main` (`72f09be`)을 `work/adaptive-rag-extension/`에 독립 복제하고 `local-m3-reproduction`을 생성했다. 기존 프로젝트에는 `src/`, `tests/`, `scripts/`, `configs/`, `notebooks/`, `reports/`, `results/`가 있다. 기존 연구 결과와 공식 저장소 체크아웃을 보존했다. 원본 GitHub 원격은 확장 저장소 URL을 가리킨다.

## MPS 확인

`torch.backends.mps.is_built()`와 `torch.backends.mps.is_available()`는 모두 `True`였다. 실제 `mps:0`에서 64×64 ones 행렬을 곱해 원소 64.0을 확인했고, 이어 동일한 무작위 FP32 2,048×2,048 행렬 두 개를 CPU와 MPS에서 각각 3회 워밍업 후 10회 연산했다. MPS 타이밍은 각 반복의 앞뒤를 동기화했다. 입력 생성과 전송은 측정 구간 밖이다.

| 항목 | 실측 |
| --- | ---: |
| CPU 중앙값 | 20.829 ms |
| MPS 중앙값 | 14.613 ms |
| 출력 최대 절대 차이 | 0.0 |
| MPS 연산 중 live tensor 메모리 | 48 MiB |
| MPS 연산 중 전체 driver 할당 | 약 1.00 GiB |
| Metal 권장 working-set 크기 | 약 11.84 GiB |

MPS CPU fallback을 `0`으로 설정했고 PyTorch의 메모리 watermark 기본값을 유지했다. Metal driver 할당과 프로세스 RSS에는 다른 종류의 메모리 및 공유 영역이 포함되어 서로 합산하지 않는다. [PyTorch MPS 설정](https://docs.pytorch.org/docs/2.9/mps_environment_variables.html) · [MPS 메모리 API](https://docs.pytorch.org/docs/2.9/mps.html)

## 설치 및 재현

저장소 루트에서 실행한다. Apple Silicon에서 네이티브로 실행되는 Python 3.12를 사용한다. 검증한 직접 및 전이 의존성은 `requirements/local-m3.txt`에 고정했다. 가상환경과 모델 캐시는 Git에서 제외된다.

```bash
PYTHON_BIN=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
  ./scripts/setup_local_m3.sh
./scripts/reproduce_local_m3.sh
```

`PYTHON_BIN`을 생략하면 `python3.12`를 사용한다. `LOCAL_M3_VENV`로 환경 위치, `LOCAL_M3_OUTPUT`으로 결과 폴더, `HF_HOME`으로 모델 캐시 위치를 지정할 수 있다. 실측 시 가상환경은 복제 저장소 위의 작업 폴더에 생성했다. 모델을 모두 캐시에 둔 뒤 반복 실행 직후의 SSD 여유는 약 42 GiB였다. 재현 기본값은 저장소 안에서 Git이 무시하는 `.venv-local-m3/`와 `.cache-local-m3/`다. 재현 스크립트는 결과를 `results/local_m3/reproduced/`에 저장한다.

`--mode fetch`는 고정 리비전의 공개 Hugging Face safetensors와 tokenizer 파일만 받는다. T5-Large와 FLAN-T5-XL의 가중치 바이트 합계는 약 14.35 GB(13.36 GiB)다. 이후 추론은 오프라인으로 강제하고, 같은 스크립트의 `--mode smoke`, `--mode suite`, `--mode compare`, `--mode sequential`, `--mode coresident`, `--mode stress`를 개별 실행할 수 있다. CPU 비교는 `--device cpu --dtype fp32`를 명시한다. [설치 스크립트](../scripts/setup_local_m3.sh) · [재현 스크립트](../scripts/reproduce_local_m3.sh) · [의존성 잠금](../requirements/local-m3.txt)

## 실행 중 문제와 조치

- 초기 샌드박스 DNS 조회가 GitHub·PyPI·Hugging Face에서 실패했고 `sysctl`과 `diskutil`도 차단됐다. 공개 다운로드와 읽기 전용 하드웨어 조사를 허용한 실행으로 재시도해 실제 응답과 장치 값을 확보했다.
- 추론 전용 가상환경에서는 `ftfy`와 `scipy`가 없어 기존 테스트 수집이 실패했다. 별도의 테스트 가상환경에 기존 `requirements/strategy.txt`를 적용하고 공식 소스 경로를 지정해 19개 테스트가 모두 통과했다. 추론 잠금 파일은 기존 실험 의존성과 분리했다.
- XL 가중치 다운로드는 약 19분 43초 걸렸다. 전송 진단용 HTTP 범위 요청 일부는 제한 시간 내 완료되지 않았고, 이미 진행 중인 Hugging Face Xet 전송은 두 shard를 모두 받았다.
- 모델 정밀도 확인 및 추론 시 발생한 문제는 [모델 실행 가능성](model_feasibility.md)에 기록했다.
