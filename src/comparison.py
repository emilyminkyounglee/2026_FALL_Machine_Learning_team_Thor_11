#compare multiple combinations
from pathlib import Path


def run_comparison(
    *,
    inputs: dict,
    config: dict,
    output_dir: Path,
) -> dict:
    """
    입력:
        inputs: 공통 데이터.
        config["comparison"]["plans"]: 비교할 고정 조합 목록.
        output_dir: 저장 기준 폴더.

    반환: 공통 result.
    records에는 조합별·seed별 validation 지표와 설정 기록.
    """
    # TODO: open-world의 후보 조합 비교 코드를 연결.
    # 각 plan의 피처/모델 설정으로 같은 seed 목록을 사용.
    # 연결: create_model → train 학습 → validation 평가.
    # TODO: seed별 원자료와 평균·표준편차 저장.
    # 표준편차 ddof도 설정으로 명시.
    # 기존 노트북의 test 비교 부분은 final로 분리.
    raise NotImplementedError("고정 조합의 validation 비교 구현 필요")