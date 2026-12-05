"""공통 전처리에서 사용하는 초기 피처 후보 선정."""

import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler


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
