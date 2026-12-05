import numpy as np
import pandas as pd


POSITION_FEATURES = [
    "outgoing_position_mean",
    "outgoing_position_std",
    "incoming_position_mean",
    "incoming_position_std",
]

# 이름, 그룹, 의미: 공통 Colab의 정의를 유지.
FEATURE_INFO = {
    "total_packets": ("양/비율", "전체 cell 수"),
    "incoming_packets": ("양/비율", "incoming cell 수"),
    "outgoing_packets": ("양/비율", "outgoing cell 수"),
    "incoming_fraction": ("양/비율", "incoming 수 / 전체 수"),
    "outgoing_fraction": ("양/비율", "outgoing 수 / 전체 수"),
    "duration_seconds": ("양/비율", "관측 지속 시간, 초"),
    "packets_per_second": ("양/비율", "전체 cell 수 / 지속 시간"),
    "iat_mean": ("시간", "인접 cell 시간 간격 평균, 초"),
    "iat_std": ("시간", "인접 cell 시간 간격 표준편차"),
    "iat_median": ("시간", "시간 간격 중앙값"),
    "iat_p90": ("시간", "시간 간격 90백분위수"),
    "iat_max": ("시간", "최대 시간 간격"),
    "iat_cv": ("시간", "시간 간격 표준편차 / 평균"),
    "incoming_iat_mean": ("시간", "incoming끼리 시간 간격 평균"),
    "incoming_iat_std": ("시간", "incoming끼리 시간 간격 표준편차"),
    "outgoing_iat_mean": ("시간", "outgoing끼리 시간 간격 평균"),
    "outgoing_iat_std": ("시간", "outgoing끼리 시간 간격 표준편차"),
    "burst_count": ("burst", "같은 방향으로 연속된 묶음 수"),
    "burst_packets_mean": ("burst", "묶음별 cell 수 평균"),
    "burst_packets_std": ("burst", "묶음별 cell 수 표준편차"),
    "burst_packets_max": ("burst", "최대 묶음 cell 수"),
    "incoming_burst_packets_mean": ("burst", "incoming 묶음 크기 평균"),
    "incoming_burst_packets_max": ("burst", "incoming 묶음 크기 최댓값"),
    "outgoing_burst_packets_mean": ("burst", "outgoing 묶음 크기 평균"),
    "outgoing_burst_packets_max": ("burst", "outgoing 묶음 크기 최댓값"),
    "direction_switches": ("burst", "방향 전환 횟수"),
    "outgoing_position_mean": ("순서", "outgoing index 평균, 0부터 시작"),
    "outgoing_position_std": ("순서", "outgoing index 표준편차"),
    "incoming_position_mean": ("순서", "incoming index 평균, 0부터 시작"),
    "incoming_position_std": ("순서", "incoming index 표준편차"),
    "incoming_first_30": ("순서", "처음 최대 30개 중 incoming 수"),
    "outgoing_first_30": ("순서", "처음 최대 30개 중 outgoing 수"),
    "outgoing_concentration_mean": ("집중도", "50개 구간별 outgoing 비율 평균"),
    "outgoing_concentration_std": ("집중도", "50개 구간별 outgoing 비율 표준편차"),
    "outgoing_concentration_max": ("집중도", "50개 구간별 outgoing 비율 최댓값"),
    "packets_first_1s": ("집중도", "첫 cell 이후 1초 이내 cell 수, 경계 포함"),
    "cumulative_cells_25": ("누적", "25% 지점 누적 outgoing 수 - incoming 수"),
    "cumulative_cells_50": ("누적", "50% 지점 누적 outgoing 수 - incoming 수"),
    "cumulative_cells_75": ("누적", "75% 지점 누적 outgoing 수 - incoming 수"),
    "cumulative_cells_100": ("누적", "전체 outgoing 수 - incoming 수"),
}

FEATURE_NAMES = list(FEATURE_INFO)


def feature_catalog():
    """반환: feature 인덱스와 group, meaning 열을 가진 정의표."""
    return pd.DataFrame.from_dict(
        FEATURE_INFO,
        orient="index",
        columns=["group", "meaning"],
    ).rename_axis("feature")


def mean_or_zero(values):
    return float(np.mean(values)) if len(values) else 0.0


def std_or_zero(values):
    # 공통 Colab과 같은 모집단 표준편차: ddof=0.
    return float(np.std(values)) if len(values) else 0.0


def max_or_zero(values):
    return float(np.max(values)) if len(values) else 0.0


def extract_features(trace) -> dict:
    """한 trace의 signed timestamp sequence를 40개 수치로 변환."""
    signed_time = np.asarray(trace, dtype=float)

    if (
        signed_time.ndim != 1
        or signed_time.size == 0
        or not np.isfinite(signed_time).all()
    ):
        raise ValueError("trace는 유한한 숫자로 구성된 비어 있지 않은 1차원 배열이어야 합니다.")

    time = np.abs(signed_time)
    time = time - time[0]

    if np.any(np.diff(time) < 0):
        raise ValueError("timestamp가 시간순으로 정렬되어 있지 않습니다.")

    # 원본 로더 및 공통 Colab과 같은 규칙: 0은 incoming.
    direction = np.where(signed_time > 0, 1, -1)
    incoming = direction == -1
    outgoing = direction == 1

    n = len(time)
    n_in = int(incoming.sum())
    n_out = int(outgoing.sum())
    duration = float(time[-1])

    iat = np.diff(time)
    in_iat = np.diff(time[incoming])
    out_iat = np.diff(time[outgoing])

    starts = np.r_[0, np.flatnonzero(direction[1:] != direction[:-1]) + 1]
    burst_lengths = np.diff(np.r_[starts, n])
    burst_directions = direction[starts]
    in_bursts = burst_lengths[burst_directions == -1]
    out_bursts = burst_lengths[burst_directions == 1]

    positions = np.arange(n)
    in_positions = positions[incoming]
    out_positions = positions[outgoing]

    concentration = [
        outgoing[i:i + 50].mean()
        for i in range(0, n, 50)
    ]

    cumulative = np.cumsum(direction)
    checkpoints = np.maximum(
        np.ceil(n * np.array([0.25, 0.50, 0.75, 1.0])).astype(int) - 1,
        0,
    )
    c25, c50, c75, c100 = cumulative[checkpoints]

    return {
        "total_packets": n,
        "incoming_packets": n_in,
        "outgoing_packets": n_out,
        "incoming_fraction": n_in / n,
        "outgoing_fraction": n_out / n,
        "duration_seconds": duration,
        "packets_per_second": n / duration if duration > 0 else 0.0,
        "iat_mean": mean_or_zero(iat), 
        "iat_std": std_or_zero(iat),
        "iat_median": float(np.median(iat)) if len(iat) else 0.0,
        "iat_p90": float(np.quantile(iat, 0.90)) if len(iat) else 0.0,
        "iat_max": max_or_zero(iat),
        "iat_cv": (
            std_or_zero(iat) / mean_or_zero(iat)
            if mean_or_zero(iat) > 0 else 0.0
        ),
        "incoming_iat_mean": mean_or_zero(in_iat),
        "incoming_iat_std": std_or_zero(in_iat),
        "outgoing_iat_mean": mean_or_zero(out_iat),
        "outgoing_iat_std": std_or_zero(out_iat),
        "burst_count": len(burst_lengths),
        "burst_packets_mean": mean_or_zero(burst_lengths),
        "burst_packets_std": std_or_zero(burst_lengths),
        "burst_packets_max": max_or_zero(burst_lengths),
        "incoming_burst_packets_mean": mean_or_zero(in_bursts),
        "incoming_burst_packets_max": max_or_zero(in_bursts),
        "outgoing_burst_packets_mean": mean_or_zero(out_bursts),
        "outgoing_burst_packets_max": max_or_zero(out_bursts),
        "direction_switches": len(burst_lengths) - 1,
        "outgoing_position_mean": mean_or_zero(out_positions),
        "outgoing_position_std": std_or_zero(out_positions),
        "incoming_position_mean": mean_or_zero(in_positions),
        "incoming_position_std": std_or_zero(in_positions),
        "incoming_first_30": int(incoming[:30].sum()),
        "outgoing_first_30": int(outgoing[:30].sum()),
        "outgoing_concentration_mean": mean_or_zero(concentration),
        "outgoing_concentration_std": std_or_zero(concentration),
        "outgoing_concentration_max": max_or_zero(concentration),
        "packets_first_1s": int((time <= 1.0).sum()),
        "cumulative_cells_25": int(c25),
        "cumulative_cells_50": int(c50),
        "cumulative_cells_75": int(c75),
        "cumulative_cells_100": int(c100),
    }


def build_feature_table(*, raw_data: dict, config: dict):
    """원본 데이터 → sample_id 인덱스의 40개 피처·메타데이터 표."""
    rows = []

    for url_id, traces in sorted(raw_data["monitored"].items()):
        for trace_index, trace in enumerate(traces):
            row = extract_features(trace)
            row.update(
                sample_id=f"mon_{url_id}_{trace_index}",
                url_id=int(url_id),
                site_label=int(url_id) // 10,
                is_monitored=1,
            )
            rows.append(row)

    for trace_index, trace in enumerate(raw_data["unmonitored"]):
        row = extract_features(trace)
        row.update(
            sample_id=f"unmon_{trace_index}",
            url_id=-1,
            site_label=-1,
            is_monitored=0,
        )
        rows.append(row)

    table = pd.DataFrame(rows).set_index("sample_id")

    if not table.index.is_unique:
        raise ValueError("sample_id가 중복됩니다.")
    if not np.isfinite(table[FEATURE_NAMES].to_numpy()).all():
        raise ValueError("피처에 NaN 또는 무한대가 있습니다.")

    return table


def prepare_inputs(*, dataset: dict, config: dict) -> dict:
    """공유 데이터 → 실험별 train/validation/test의 X, y, meta."""
    experiment = config["experiment"]
    table = dataset["table"]

    if experiment == "closed_world":
        table = table.loc[table["is_monitored"].eq(1)]
    elif experiment not in {"open_binary", "open_multiclass"}:
        raise ValueError(f"지원하지 않는 실험: {experiment}")

    result = {
        key: dataset[key]
        for key in [
            "feature_names", "feature_sets", "source_id", "split_id"
        ]
    }

    for split in ["train", "validation", "test"]:
        part = table.loc[table["split"].eq(split)].copy()

        if part.empty:
            raise ValueError(f"{experiment}/{split} 데이터가 없습니다.")

        if experiment == "open_binary":
            # 메타데이터 is_monitored는 0/1 그대로 보존.
            # 모델용 binary 라벨만 팀원 코드에 맞춰 -1/1로 변환.
            y = part["is_monitored"].map({0: -1, 1: 1})
        else:
            y = part["site_label"].copy()

        result[split] = {
            "X": part[dataset["feature_names"]].copy(),
            "y": y.astype(int).rename("target"),
            "meta": part[
                ["url_id", "site_label", "is_monitored"]
            ].copy(),
        }

    return result