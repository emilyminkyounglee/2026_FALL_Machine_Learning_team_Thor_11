#expected score, choose threshold, evaluation
def predict_table(
    *,
    model,
    part: dict,
    feature_names: list,
    experiment: str,
) -> dict:
    """
    입력:
        model: 학습된 모델.
        part: inputs의 train/validation/test 중 하나.
        feature_names: 이번 실행에서 사용할 피처와 순서.
        experiment: 실험 종류.

    반환:
        {
            "table": 예측 DataFrame,
            "classes": 모델 클래스 순서,
            "score_kind": 점수 종류,
            "predict_seconds": 측정 시간,
        }

    table 공통 열:
        sample_id, site_label, is_monitored,
        y_true, default_prediction.

    open-world 추가 열:
        monitor_score, candidate_site,
        class_score_* (클래스별 원시 점수가 있는 경우).
    """
    # TODO: open-world 노트북의 predict_table 코드를 연결.
    # 전역 features 대신 feature_names를 사용.
    # closed-world는 기본 예측을 이용하는 경로 추가.
    # SVM decision score와 확률을 구분해 기록.
    raise NotImplementedError("예측 테이블 생성 필요")


def choose_threshold(*, predictions: dict, config: dict) -> dict:
    """
    입력: validation의 predict_table 결과와 임계값 정책.
    반환: {"threshold": 확정값 또는 None, "sweep": 임계값별 표 또는 None}.

    closed-world는 임계값이 없으므로 구현 시 명시적으로 None 처리.
    """
    # TODO: open-world 노트북의 threshold_table/choose_threshold 연결.
    # binary는 TPR_detection, multiclass는 TPR_correct_site 기준.
    # FPR 한도와 동률 처리 규칙은 config에서 받음.
    raise NotImplementedError("validation 임계값 선택 필요")


def evaluate(*, predictions: dict, threshold, config: dict) -> dict:
    """
    입력: 예측 테이블, 사용할 임계값, 실험 설정.
    반환: {"지표명": 수치, ...}.

    closed-world: accuracy, macro_f1 등.
    open-world: FPR, TPR_detection, TPR_correct_site 등.
    """
    # TODO: 기존 지표 계산 코드를 연결.
    # open multiclass의 탐지 성공과 정확한 사이트 식별을 구분.
    # closed-world는 default_prediction으로 평가.
    raise NotImplementedError("평가 지표 계산 필요")