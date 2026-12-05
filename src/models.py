#create modes LR, SVM, and RF
def create_model(*, model_name: str, params: dict, seed: int):
    """
    입력:
        model_name: lr / rbf_svm / rf.
        params: 모델별 하이퍼파라미터.
        seed: 실행 seed.

    반환: 아직 학습하지 않은 모델 또는 전처리 포함 Pipeline.
    """
    # TODO: 팀원의 모델 생성 코드를 연결.
    # LR/SVM의 StandardScaler는 Pipeline 내부에서 학습.
    # TODO: params가 모델 인자인지 Pipeline 인자인지 규칙 통일.
    raise NotImplementedError("모델 생성 구현 필요")