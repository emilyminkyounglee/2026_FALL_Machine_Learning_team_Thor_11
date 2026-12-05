# 데이터 준비

자세한 실행 순서는 레포 루트의 [README](../README.md)를 참고하세요.

- 원본: [공유 Google Drive 폴더](https://drive.google.com/drive/folders/1dJ-tQItZIrpkDRLGFVkdqyN8g2a8GDYX)에서
  `mon_standard`와 `un_mon10` 데이터를 다운로드합니다. 압축 파일이면 압축을 푼 뒤,
  PKL 파일을 `mon_standard.pkl`, `unmon_standard10.pkl`이라는 이름으로 `data/raw/`에 배치합니다.
  다운로드한 파일명이 `un_mon10.pkl`이면 `unmon_standard10.pkl`로 변경합니다.
- 공통 전처리: `python -m src.data --config configs/closed_world.yaml`.
- 공통 실험 입력: 같은 실행에서 생성된 `features_40_with_labels_and_splits.csv`와
  `selection_settings.json`을 `data/processed/feature_outputs/`에 함께 둡니다.
- 팀 공유 ZIP을 받았다면 압축을 풀고 위 두 파일이 직접 들어 있는 폴더를 지정합니다.
- 위치가 다르면 `run.py --data-dir <폴더>`를 사용합니다.
- PKL과 전처리 데이터는 Git에 포함하지 않습니다.
- 네 팀원 실험 모두 저장된 피처·분할·초기 후보를 사용하며, 각자 전처리를 다시 수행하지 않습니다.
