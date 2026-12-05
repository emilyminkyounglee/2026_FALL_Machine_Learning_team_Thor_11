#read from results and analyize graphs and errors 
from pathlib import Path


def run_report(*, config: dict, results_dir: Path) -> dict:
    """
    입력: 실험/분석 설정과 저장된 결과 폴더.
    반환: 공통 result. artifacts에 표·그래프·분석 파일 경로 기록.

    필요한 샘플 메타데이터와 피처는 저장된 결과의 참조 경로로 읽음.
    """
    # TODO: 결과 설정, 지표, 예측, 임계값 sweep 파일 읽기.
    # TODO: 팀원의 표·그래프·오탐/미탐 분석 코드 연결.
    # TODO: 데이터 버전·분할·학습 정책이 다른 결과를 구분.
    # 학습·튜닝·임계값 재선택은 수행하지 않음.
    raise NotImplementedError("저장 결과 분석 구현 필요")