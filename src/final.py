#create final evaluation from chosen config
from pathlib import Path


def run_final(
    *,
    inputs: dict,
    config: dict,
    output_dir: Path,
) -> dict:
    """
    입력:
        config["final"]["plans"]: 사전에 확정한 평가 계획 목록.
        각 plan의 모델·피처·params·seed·학습/임계값 정책을 사용.

    반환: 공통 result.
    records에는 plan별·seed별 test 지표 기록.
    artifacts에는 예측·설정·임계값 파일 경로 기록.
    """
    # TODO: 팀원의 최종 평가 코드를 연결.
    # train 또는 train_validation 학습 정책을 명시적으로 적용.
    # open-world:
    #   확정된 모델/피처/규칙으로 train 학습.
    #   validation에서 seed별 임계값 확정 후 test에 그대로 적용.
    #   저장된 임계값을 재사용하면 대응 모델/seed 일치 검증.
    # TODO: 테스트 전에 확정 계획을 저장하고 이후 변경하지 않음.
    # TODO: seed별 결과와 집계 결과를 고유 실행 폴더에 저장.
    raise NotImplementedError("확정 계획의 최종 평가 구현 필요")