#choose bottom-up or top-down feature exploration

import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from pathlib import Path


def select_initial_candidates(
        *,
        X_train,
        y_train,
        n_features: int,
        corr_limit: float,
        seed: int,
) -> dict:
    """train의 MI 순위와 Spearman 상관으로 초기 후보를 선정."""
    if not X_train.index.equals(y_train.index):
        raise ValueError("피처와 라벨의 sample_id 순서가 다릅니다.")
    if n_features < 1 or not 0 < corr_limit <= 1:
        raise ValueError("후보 수 또는 상관 기준이 올바르지 않습니다.")

    varying = X_train.columns[X_train.nunique() > 1].tolist()
    if not varying:
        raise ValueError("변화가 있는 피처가 없습니다.")

    scaled = StandardScaler().fit_transform(X_train[varying])
    mi = mutual_info_classif(
        scaled,
        y_train,
        discrete_features=False,
        n_neighbors=3,
        random_state=seed,
    )

    ranked = pd.Series(mi, index=varying).sort_values(
        ascending=False,
        kind="stable",
    )
    abs_corr = X_train[varying].corr(method="spearman").abs()

    selected = []
    decisions = []

    for feature, score in ranked.items():
        max_corr = (
            float(abs_corr.loc[feature, selected].max())
            if selected else 0.0
        )

        if len(selected) >= n_features:
            reason = f"보류: {n_features}개 선정 완료"
        elif max_corr >= corr_limit:
            redundant = abs_corr.loc[feature, selected].idxmax()
            reason = f"제외: {redundant}와 높은 상관"
        else:
            selected.append(feature)
            reason = "선택"

        decisions.append({
            "feature": feature,
            "MI": float(score),
            "max_abs_rho": max_corr,
            "decision": reason,
        })

    ranking = pd.DataFrame(decisions).set_index("feature")
    return {"features": selected, "ranking": ranking}


def run_selection(
    *,
    inputs: dict,
    config: dict,
    model_name: str,
    strategy: str,
    output_dir: Path,
) -> dict:
    """
    입력: 공통 inputs, 모델, 전략, selection 설정, 저장 기준 폴더.
    반환: 공통 result.

    records에는 후보별 피처 목록·validation 지표·추가/제거 이력 기록.
    최종 선택 피처는 다음 tune/compare 단계가 읽을 수 있게 저장.

    모델 설정:
        tuning_result가 있으면 해당 설정을 읽음.
        없으면 model_params의 명시적 설정을 사용.
    """
    # TODO: closed bottom_up → bottom_up_selection 코드 연결.
    # TODO: closed top_down → backward_elimination 코드 연결.
    # TODO: open top_down → td_score 및 제거 반복 코드 연결.
    # TODO: open bottom_up → 링크를 받은 뒤 연결.
    # 결과 목록만 불러오는 것으로 bottom-up 탐색을 대신하지 않음.
    # TODO: 선택 이력과 선택 결과를 고유 실행 폴더에 저장.
    # test는 사용하지 않음.
    raise NotImplementedError("실험별 피처 선택 구현 필요")