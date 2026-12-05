#search hyperparameters
from pathlib import Path


def run_tuning(
    *,
    inputs: dict,
    config: dict,
    model_name: str,
    output_dir: Path,
) -> dict:
    """
    입력: 공통 inputs, tuning 설정, 모델명, 저장 기준 폴더.
    반환: 공통 result. records에 후보별 params와 validation 지표 기록.

    피처 입력:
        selection_result가 있으면 저장된 선택 피처를 사용.
        없으면 feature_set의 초기 피처를 사용.
    """
    # TODO: 팀원의 하이퍼파라미터 탐색 코드를 연결.
    # 연결: create_model → train 학습 → validation 예측/평가.
    # open-world는 후보별 validation 임계값과 점수도 기록.
    # TODO: 결과를 output_dir 아래 고유 실행 폴더에 저장.
    # test는 사용하지 않음.
    raise NotImplementedError("튜닝 단계 구현 필요")