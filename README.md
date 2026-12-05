# Team Thor — Website Fingerprinting

이화여자대학교 2026 컴퓨터공학과 머신러닝 팀 프로젝트.
공통 전처리가 만든 데이터를 사용해 Closed-world / Open-world 실험을 실행합니다.

## 실행 환경 준비

Python 3.12 환경에서 코드 import와 공통 데이터 로드를 확인했습니다.
전체 학습과 성능 재현 검증은 별도로 진행해야 합니다. GPU는 필요하지 않습니다.

레포 루트에서 실행합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows에서는 활성화 명령 대신 `.venv\Scripts\activate`를 사용합니다.
Colab에서도 레포를 작업 디렉터리로 설정하고 같은 명령을 실행할 수 있습니다.
노트북 셀에서 셸 명령을 실행할 때만 앞에 `!`를 붙입니다.
코드 자체에는 Drive 연결이나 Colab 업로드가 필요하지 않습니다.

## 1. 공통 데이터 준비 (팀에서 한 번)

[공유 Google Drive 폴더](https://drive.google.com/drive/folders/1dJ-tQItZIrpkDRLGFVkdqyN8g2a8GDYX)에서
`mon_standard`와 `un_mon10` 데이터를 다운로드한 뒤 `data/raw/`에 넣습니다.
압축 파일이면 먼저 압축을 풀고, 실제 PKL 파일명을 아래와 같이 맞춥니다.
특히 unmonitored 데이터의 파일명이 `un_mon10.pkl`이면 코드에서 사용하는 `unmon_standard10.pkl`로 변경합니다.
원본 데이터는 Git에 포함되지 않습니다.

```text
data/raw/
  mon_standard.pkl
  unmon_standard10.pkl
```

```bash
python -m src.data --config configs/closed_world.yaml
```

이 명령은 Closed/Open 모두의 초기 후보를 생성합니다. 실험마다 전처리를 반복하지 않습니다.
40개 피처 추출, 70/15/15 층화 분할, train-only MI·Spearman 기반 초기 후보 선정을 수행합니다.
기존 데이터 덮어쓰기를 막기 위해 출력 폴더가 비어 있지 않으면 중단합니다.

다른 위치를 사용하려면:

```bash
python -m src.data --config configs/closed_world.yaml --raw-dir /path/to/raw --output-dir /path/to/shared_features
```

기존 팀 공통 데이터를 받았다면 전처리는 생략합니다. ZIP은 압축을 풀고,
아래 두 파일이 **직접 들어 있는 폴더**를 `--data-dir`로 지정합니다.

```text
data/processed/feature_outputs/
  features_40_with_labels_and_splits.csv
  selection_settings.json
```

전처리가 생성하는 다른 CSV들은 보관해도 됩니다. 실험에는 위 두 파일만 필요하며,
`open_train_15.csv` 같은 별도 분할 CSV는 필요하지 않습니다.
모든 팀원은 같은 CSV와 JSON 쌍을 사용해야 합니다. 각 코드에서 재분할하거나 15개 후보를 다시 선정하지 않습니다.

## 2. 학습 없이 입력 확인

```bash
python run.py --experiment closed_world --strategy bottom_up --check-only
python run.py --experiment closed_world --strategy top_down --check-only
python run.py --experiment open_binary --strategy top_down --check-only
python run.py --experiment open_multiclass --strategy top_down --check-only
python run.py --experiment open_binary --strategy bottom_up --check-only
python run.py --experiment open_multiclass --strategy bottom_up --check-only
```

`--check-only`는 해당 실험 모듈 import, 필수 열·피처 목록·라벨·분할·입력 해시를 확인합니다.
학습하거나 결과 폴더를 만들지 않습니다. 전체 실험 성공이나 성능 재현을 검증하는 옵션은 아닙니다.

| 실험 | Train | Validation | Test | 클래스 수 |
|---|---:|---:|---:|---:|
| Closed-world | 13,300 | 2,850 | 2,850 | 95 |
| Open-world binary | 20,300 | 4,350 | 4,350 | 2 |
| Open-world multiclass | 20,300 | 4,350 | 4,350 | 96 |

## 3. 실험 실행 

```bash
# Closed-world Bottom-up
python run.py --experiment closed_world --strategy bottom_up

# Closed-world Top-down
python run.py --experiment closed_world --strategy top_down

# Open-world Bottom-up: 이진 분류
python run.py --experiment open_binary --strategy bottom_up

# Open-world Bottom-up: 96클래스 분류
python run.py --experiment open_multiclass --strategy bottom_up

# Open-world Top-down: 이진 분류
python run.py --experiment open_binary --strategy top_down

# Open-world Top-down: 96클래스 분류
python run.py --experiment open_multiclass --strategy top_down
```

각 명령은 RF, RBF-SVM, LR을 모두 대상으로 **피처 선택 → 튜닝 → test 평가 → 표·그래프 저장**을 수행합니다.
Open-world는 Bottom-up과 Top-down 모두 지정한 시나리오만 실행합니다.
이 실행 경로에서는 예전 `--stage`, `--model`, `--results` 옵션을 사용하지 않습니다.

공통 입력과 결과 폴더를 직접 지정할 수도 있습니다.

```bash
python run.py --experiment open_binary --strategy top_down --data-dir /path/to/shared_features --output-dir /path/to/new_run
```

- `--data-dir` 생략: `configs/<experiment>.yaml`의 `data.directory`. YAML 상대 경로는 레포 루트 기준입니다.
- CLI로 전달하는 상대 경로: 명령을 실행한 작업 디렉터리 기준입니다.
- `--output-dir` 생략: `results/<experiment>/<strategy>/<실행시각>/`.
- 이미 존재하는 출력 폴더는 빈 폴더라도 거부합니다. 기존 결과나 체크포인트를 덮어쓰지 않습니다.
- 통합 CLI는 새 실행만 지원합니다. 기존 코드의 체크포인트 저장은 유지하되, 이어하기 옵션은 제공하지 않습니다.
- 그래프는 창을 띄우지 않고 JPEG로 저장합니다.
- 실행 시간은 아직 측정하지 않았습니다. 반복적인 피처 탐색과 SVM 튜닝은 오래 걸릴 수 있습니다.
- 학습 완료 후 결과를 보고 피처·파라미터를 다시 고르는 데 test를 사용하지 않습니다.

## 4. 결과 확인

모든 실행 폴더의 `run_manifest.json`에 입력 파일 해시, 분할 해시, 피처 목록,
실험 코드 해시, Python 및 주요 패키지 버전을 기록합니다.
파일명과 모델별 표 형식은 팀원 코드의 기존 형식을 유지했습니다.

| 실험 | 주요 결과 파일 |
|---|---|
| Closed Bottom-up | `validation_summary.csv`, `before_test_metrics.csv`, `after_test_metrics.csv`, `*.jpeg`, 모델 `*.joblib`, 체크포인트 JSON |
| Closed Top-down | `closed_topdown_summary.csv`, `closed_topdown_test.csv`, `topdown_*.csv`, `tuning_*.csv`, `*.jpg` |
| Open Bottom-up | `selected_k.csv`, `forward_*.csv`, `tuning_*.csv`, `before_after.csv`, `before_after_summary.csv`, `test_results.csv`, `test_predictions_*.csv`, `figures/*.jpg` |
| Open Top-down | `topdown_steps.csv`, `topdown_selected.json`, `tuning_summary.csv`, `tuned_selected.json`, `final_test_summary.csv`, `*.jpg` |

Closed Top-down은 결과 폴더 옆에 `<실행폴더명>_results.zip`, Open Bottom-up은 `<실행폴더명>.zip`도 만듭니다.
수치 CSV는 대체로 0~1 비율이고 그래프는 백분율로 표시합니다. 표의 열 이름과 그래프 축을 확인합니다.

## 유지한 실험 조건

- 모든 실험은 train으로만 학습하며, LR/SVM의 StandardScaler도 train에만 fit합니다.
- 초기 RF: 300 trees, max_depth=None, min_samples_leaf=1, max_features=sqrt, class_weight=None.
- 초기 SVM: RBF kernel, C=1, gamma=scale, class_weight=None.
- 초기 LR: C=1, solver=lbfgs, max_iter=3000, class_weight=None.
- Closed Bottom-up의 RF는 메모리 절약을 위해 n_jobs=1, 나머지 세 코드는 n_jobs=-1입니다. Open Bottom-up의 LR/SVM 후보 평가도 joblib으로 병렬 실행합니다.
- Closed Bottom-up은 validation accuracy 최고점의 피처 조합을 선택합니다.
- 두 Top-down과 Open Bottom-up은 validation 최고점에서 1%p 이내인 가장 작은 피처 조합을 선택합니다.
- 튜닝 탐색 범위는 팀원별 기존 범위를 유지했습니다. 동일한 탐색 범위로 바꾼 것이 아닙니다.
- Closed-world는 Accuracy, Macro Precision/Recall, 사이트별 OvR ROC를 평가합니다.
  Bottom-up은 Macro-F1과 클래스별 AUC의 평균도 저장합니다.
  Top-down AUC는 고정 FPR grid에서 보간한 macro ROC 곡선의 면적입니다.
- Closed Bottom-up / Open Bottom-up / Open Top-down은 튜닝 전후를 test에서 평가하고, Closed Top-down은 튜닝 후를 평가합니다.
- Open-world는 validation FPR ≤ 1%에서 binary는 detection TPR, multiclass는 correct-site TPR로 선택합니다.
  이 임계값을 test에 그대로 적용하므로 test FPR이 1% 이하라고 보장되지는 않습니다.
- Open Bottom-up은 동점 후보를 validation ROC-AUC로 비교합니다. RF의 튜닝 전후 validation 비교는
  시드 `[42, 0, 1, 2, 3]`을 사용하고 LR/SVM은 시드 42만 사용합니다. Test는 모든 모델이 시드 42입니다.
- Open-world multiclass의 Precision/Recall은 unknown을 포함한 96개 클래스의 macro 평균입니다.
  **Open-world ROC/AUC는 두 시나리오 모두 monitored 대 unmonitored 탐지 지표**입니다.

## 코드 구조

```text
run.py                              # 인자, 공통 입력 확인, 담당 함수 호출, 실행 기록
src/data.py                         # 공통 전처리 진입점 + load_experiment_inputs
src/features.py                     # 공통 40개 피처 추출
src/selection.py                     # 공통 초기 후보 선정 함수
configs/                            # 공통 전처리 설정과 데이터 경로
LSW_ClosedWorld_Bottomup/             # Closed Bottom-up run_experiment
KNE_ClosedWorld-Topdown/              # Closed Top-down run_experiment
Openworld_Topdown/                   # Open Top-down run_experiment
YR_OpenWorld_Bottomup/               # Open Bottom-up run_experiment
```

각 `run_experiment(*, inputs, output_dir)`는 공통 로더의 반환값과 run.py가 만든 새 결과 폴더를 받습니다.
팀원 파일을 직접 실행하는 대신 레포 루트의 run.py를 사용합니다.
`src/models.py`, `src/tuning.py`, `src/final.py` 등의 기존 통합 뼈대와
`notebooks/reference/`의 과거 자료는 이 실행 경로에서 사용하지 않습니다.

## 학습 없는 연결 검사

```bash
python -m unittest discover -s tests -v
```

공통 데이터의 분할·후보를 유지하는지, 지원하는 여섯 명령이 담당 함수로 연결되는지,
입력 오류와 기존 출력 폴더를 거부하는지 확인합니다. 모델 학습은 실행하지 않습니다.
