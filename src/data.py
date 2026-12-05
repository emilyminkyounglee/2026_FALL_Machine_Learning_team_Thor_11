#write read data and provide a bases for train/validation/test data

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml

from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "validation", "test"]


def resolve_path(config: dict, value) -> Path:
    """설정의 상대 경로를 레포 루트 기준으로 해석한다."""
    path = Path(value).expanduser()

    if path.is_absolute():
        return path

    return Path(config.get("project_root", ROOT)) / path


def split_fingerprint(table) -> str:
    """샘플별 분할 배정의 해시를 계산한다. 행 순서에는 영향받지 않는다."""
    text = table["split"].sort_index().to_csv(
        index=True,
        lineterminator="\n",
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_raw_data(*, config: dict) -> dict:
    """
    data/raw에 배치한 수업 제공 PKL 두 개를 읽는다.

    반환:
        {
            "monitored": monitored 원본 데이터,
            "unmonitored": unmonitored 원본 데이터,
        }
    """
    directory = resolve_path(
        config,
        config["data"]["raw_directory"],
    )

    with (directory / "mon_standard.pkl").open("rb") as file:
        monitored = pickle.load(file)

    with (directory / "unmon_standard10.pkl").open("rb") as file:
        unmonitored = pickle.load(file)

    return {
        "monitored": monitored,
        "unmonitored": unmonitored,
    }


def assign_splits(*, table, config: dict):
    """
    공통 Colab과 같은 trace 단위 층화 분할을 수행한다.

    분할 비율:
        train: 70%
        validation: 15%
        test: 15%

    층화 기준:
        site_label

    반환:
        split 열을 추가한 새로운 테이블.
    """
    seed = config["preprocessing"]["seed"]

    train_ids, other_ids = train_test_split(
        table.index,
        test_size=0.30,
        random_state=seed,
        stratify=table["site_label"],
    )

    validation_ids, test_ids = train_test_split(
        other_ids,
        test_size=0.50,
        random_state=seed,
        stratify=table.loc[other_ids, "site_label"],
    )

    result = table.copy()
    result["split"] = ""
    result.loc[train_ids, "split"] = "train"
    result.loc[validation_ids, "split"] = "validation"
    result.loc[test_ids, "split"] = "test"

    # 공통 Colab의 초기 MI 계산은 train_ids 순서로 수행된다.
    # 초기 후보를 다시 계산할 때 사용할 수 있도록 순서를 보존한다.
    result.attrs["initial_selection_train_ids"] = train_ids.tolist()

    return result


def load_data(*, config: dict) -> dict:
    """
    저장된 공통 피처 파일을 읽는다.

    피처 재추출, 데이터 재분할, 초기 후보 재선정은 수행하지 않는다.

    반환:
        {
            "table": 전체 피처와 메타데이터 테이블,
            "feature_names": 전체 40개 피처명,
            "feature_sets": 실험별 후보 피처 목록,
            "source_id": 입력 CSV의 해시,
            "split_id": 샘플별 분할 배정의 해시,
        }
    """
    from src.features import FEATURE_NAMES, POSITION_FEATURES

    directory = resolve_path(
        config,
        config["data"]["directory"],
    )
    table_path = (
        directory / "features_40_with_labels_and_splits.csv"
    )

    table = pd.read_csv(
        table_path,
        index_col="sample_id",
    )
    catalog = pd.read_csv(
        directory / "feature_catalog_40.csv",
        index_col="feature",
    )

    with (directory / "selection_settings.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    required = {
        "url_id",
        "site_label",
        "is_monitored",
        "split",
        *FEATURE_NAMES,
    }

    missing = required - set(table.columns)
    if missing:
        raise ValueError(
            f"필수 열이 없습니다: {sorted(missing)}"
        )

    if table.index.hasnans or not table.index.is_unique:
        raise ValueError(
            "sample_id에 결측값 또는 중복값이 있습니다."
        )

    if catalog.index.tolist() != FEATURE_NAMES:
        raise ValueError(
            "피처 정의표의 이름 또는 순서가 코드와 일치하지 않습니다."
        )

    if set(table["split"]) != set(SPLITS):
        raise ValueError(
            "split에는 train, validation, test가 모두 있어야 합니다."
        )

    if not table["is_monitored"].isin([0, 1]).all():
        raise ValueError(
            "is_monitored는 0 또는 1이어야 합니다."
        )

    values = table[FEATURE_NAMES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "피처에 NaN 또는 무한대가 있습니다."
        )

    monitored = table["is_monitored"].eq(1)

    if not table.loc[~monitored, "site_label"].eq(-1).all():
        raise ValueError(
            "unmonitored 샘플의 site_label은 -1이어야 합니다."
        )

    if not table.loc[monitored, "site_label"].ge(0).all():
        raise ValueError(
            "monitored 샘플의 site_label은 0 이상이어야 합니다."
        )

    feature_sets = {
        "all40": FEATURE_NAMES.copy(),
        "closed15": settings["closed_features"],
        "open15": settings["open_features"],
        "closed19_position": settings.get(
            "closed19_position_features",
            list(
                dict.fromkeys(
                    settings["closed_features"]
                    + POSITION_FEATURES
                )
            ),
        ),
    }

    for name, features in feature_sets.items():
        if not features or len(features) != len(set(features)):
            raise ValueError(
                f"{name}: 피처 목록이 비어 있거나 중복되어 있습니다."
            )

        unknown = set(features) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(
                f"{name}: 정의되지 않은 피처가 있습니다: "
                f"{sorted(unknown)}"
            )

    if len(feature_sets["closed15"]) != 15:
        raise ValueError(
            "closed15의 후보 수가 15개가 아닙니다."
        )

    if len(feature_sets["open15"]) != 15:
        raise ValueError(
            "open15의 후보 수가 15개가 아닙니다."
        )

    if len(feature_sets["closed19_position"]) != 19:
        raise ValueError(
            "closed19_position의 후보 수가 19개가 아닙니다."
        )

    split_id = split_fingerprint(table)
    expected_split_id = settings.get("split_id")

    if (
        expected_split_id is not None
        and expected_split_id != split_id
    ):
        raise ValueError(
            "저장된 분할 식별자와 CSV의 split이 일치하지 않습니다."
        )

    source_id = hashlib.sha256(
        table_path.read_bytes()
    ).hexdigest()
    expected_source_id = settings.get("source_id")

    if (
        expected_source_id is not None
        and expected_source_id != source_id
    ):
        raise ValueError(
            "CSV 파일이 공유 시점의 내용과 다릅니다."
        )

    return {
        "table": table,
        "feature_names": FEATURE_NAMES.copy(),
        "feature_sets": feature_sets,
        "source_id": source_id,
        "split_id": split_id,
    }


def prepare_shared_data(*, config: dict) -> Path:
    """
    원본 PKL에서 공통 피처, 분할, 초기 후보를 생성하고 저장한다.

    생성 파일:
        features_40_with_labels_and_splits.csv
        feature_catalog_40.csv
        closed_selection_details.csv
        open_selection_details.csv
        selection_settings.json
    """
    from src.features import (
        FEATURE_NAMES,
        POSITION_FEATURES,
        build_feature_table,
        feature_catalog,
    )
    from src.selection import select_initial_candidates

    output_dir = resolve_path(
        config,
        config["data"]["directory"],
    )

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"출력 폴더가 비어 있지 않습니다: {output_dir}\n"
            "기존 공유 데이터를 유지하고, "
            "새로운 출력 경로를 설정하세요."
        )

    raw_data = load_raw_data(config=config)
    table = build_feature_table(
        raw_data=raw_data,
        config=config,
    )
    del raw_data

    table = assign_splits(
        table=table,
        config=config,
    )

    # 원본 Colab과 같은 행 순서로 초기 MI를 계산한다.
    train_ids = table.attrs["initial_selection_train_ids"]
    train = table.loc[train_ids]
    closed_train = train.loc[
        train["is_monitored"].eq(1)
    ]

    preprocessing = config["preprocessing"]
    common = {
        "n_features": preprocessing["n_features"],
        "corr_limit": preprocessing["corr_limit"],
        "seed": preprocessing["seed"],
    }

    closed = select_initial_candidates(
        X_train=closed_train[FEATURE_NAMES],
        y_train=closed_train["site_label"],
        **common,
    )

    opened = select_initial_candidates(
        X_train=train[FEATURE_NAMES],
        # 초기 후보 선정에는 공통 Colab과 같은 0/1 라벨 사용.
        y_train=train["is_monitored"],
        **common,
    )

    # closed15와 open15라는 이름으로 공유하므로 개수를 확인한다.
    if (
        len(closed["features"]) != 15
        or len(opened["features"]) != 15
    ):
        raise ValueError(
            "초기 후보가 15개로 선정되지 않았습니다. "
            "상관 기준과 후보 수를 확인하고, "
            "필요하면 후보 집합 이름도 함께 변경하세요."
        )

    # 기존 closed15를 유지하면서 위치 피처 4개를 추가한다.
    closed19 = list(
        dict.fromkeys(
            closed["features"] + POSITION_FEATURES
        )
    )

    if len(closed19) != 19:
        raise ValueError(
            "closed15와 위치 피처 4개 사이에 중복이 있습니다. "
            "19개 후보라는 실험 조건을 다시 확인하세요."
        )

    catalog = feature_catalog()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    table_path = (
        output_dir / "features_40_with_labels_and_splits.csv"
    )
    table.to_csv(
        table_path,
        encoding="utf-8-sig",
    )
    catalog.to_csv(
        output_dir / "feature_catalog_40.csv",
        encoding="utf-8-sig",
    )

    for name, result in [
        ("closed", closed),
        ("open", opened),
    ]:
        result["ranking"].join(catalog).to_csv(
            output_dir / f"{name}_selection_details.csv",
            encoding="utf-8-sig",
        )

    settings = {
        "random_state": preprocessing["seed"],
        "correlation_limit": preprocessing["corr_limit"],
        "closed_features": closed["features"],
        "open_features": opened["features"],
        "closed19_position_features": closed19,
        "split": "stratified trace split 70/15/15",
        "initial_selection_train_ids": train_ids,
        "open_target": "monitored=1, unmonitored=0",
        "split_id": split_fingerprint(table),
        "source_id": hashlib.sha256(
            table_path.read_bytes()
        ).hexdigest(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
    }

    with (output_dir / "selection_settings.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            settings,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("분할별 monitored/unmonitored 샘플 수:")
    print(
        pd.crosstab(
            table["split"],
            table["is_monitored"],
        )
    )
    print("closed15:", closed["features"])
    print("closed19_position:", closed19)
    print("open15:", opened["features"])
    print("저장 위치:", output_dir)

    return output_dir


def load_experiment_inputs(*, data_dir, experiment: str) -> dict:
    """세 팀원 실험의 공통 입력. 저장된 피처·분할·후보 순서를 그대로 읽습니다.

    table: sample_id 열을 포함한 전체 40개 피처 테이블.
    parts: 실험 대상의 train/validation/test DataFrame. closed는 monitored만 포함.
    features: settings에 저장된 closed_features 또는 open_features 목록.
    데이터 재분할과 피처 재선정은 하지 않습니다. 파일을 생성하지 않습니다.
    """
    from src.features import FEATURE_NAMES

    if experiment not in {"closed_world", "open_binary", "open_multiclass"}:
        raise ValueError(f"지원하지 않는 실험입니다: {experiment}")
    directory = Path(data_dir).expanduser().resolve()
    table_path = directory / "features_40_with_labels_and_splits.csv"
    settings_path = directory / "selection_settings.json"
    for path in (table_path, settings_path):
        if not path.is_file():
            raise FileNotFoundError(f"공통 전처리 결과가 없습니다: {path}")
    table = pd.read_csv(table_path)
    with settings_path.open(encoding="utf-8") as file:
        settings = json.load(file)

    metadata = {"sample_id", "url_id", "site_label", "is_monitored", "split"}
    missing = (metadata | set(FEATURE_NAMES)) - set(table.columns)
    if missing:
        raise ValueError(f"공통 데이터에 필수 열이 없습니다: {sorted(missing)}")
    if table[list(metadata)].isna().any().any() or not table.sample_id.is_unique:
        raise ValueError("메타데이터에 결측값이 있거나 sample_id가 중복됩니다.")
    if not np.isfinite(table[FEATURE_NAMES].to_numpy(dtype=float)).all():
        raise ValueError("공통 피처에 결측값 또는 무한대가 있습니다.")
    if set(table["split"]) != set(SPLITS):
        raise ValueError("split은 train, validation, test여야 합니다.")
    if set(table.is_monitored) != {0, 1}:
        raise ValueError("is_monitored는 0과 1이어야 합니다.")
    if not table.loc[table.is_monitored.eq(0), "site_label"].eq(-1).all():
        raise ValueError("unmonitored의 site_label은 -1이어야 합니다.")
    if set(table.loc[table.is_monitored.eq(1), "site_label"]) != set(range(95)):
        raise ValueError("monitored 사이트 라벨은 0~94여야 합니다.")
    for key in ("closed_features", "open_features"):
        candidates = settings.get(key)
        if (not isinstance(candidates, list) or len(candidates) != 15
                or not all(isinstance(f, str) for f in candidates)
                or len(set(candidates)) != 15 or not set(candidates) <= set(FEATURE_NAMES)):
            raise ValueError(f"{key}는 공통 피처 중 서로 다른 15개여야 합니다.")

    source_id = hashlib.sha256(table_path.read_bytes()).hexdigest()
    split_id = split_fingerprint(table.set_index("sample_id"))
    for key, actual in (("source_id", source_id), ("split_id", split_id)):
        if key in settings and settings[key] != actual:
            raise ValueError(f"CSV와 selection_settings.json의 {key}가 다릅니다.")

    is_closed = experiment == "closed_world"
    target = table.loc[table.is_monitored.eq(1)] if is_closed else table
    parts = {s: target.loc[target["split"].eq(s)].copy() for s in SPLITS}
    expected_classes = set(range(95)) if is_closed else {-1, *range(95)}
    for name, part in parts.items():
        if set(part.site_label) != expected_classes:
            raise ValueError(f"{name}: 실험에 필요한 사이트 클래스가 누락됐습니다.")
    return {
        "experiment": experiment,
        "data_dir": directory,
        "table": table,
        "parts": parts,
        "features": list(settings["closed_features" if is_closed else "open_features"]),
        "settings": settings,
        "source_id": source_id,
        "split_id": split_id,
        "settings_id": hashlib.sha256(settings_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="공통 40개 피처, 데이터 분할, 초기 후보 생성"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "closed_world.yaml",
    )
    parser.add_argument("--raw-dir", type=Path, help="원본 PKL 두 개가 있는 폴더")
    parser.add_argument("--output-dir", type=Path, help="공통 데이터 저장 폴더 (비어 있어야 함)")
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "설정 파일은 YAML 키-값 구조여야 합니다."
        )

    config["project_root"] = str(ROOT)
    if args.raw_dir is not None:
        config["data"]["raw_directory"] = str(args.raw_dir.expanduser().resolve())
    if args.output_dir is not None:
        config["data"]["directory"] = str(args.output_dir.expanduser().resolve())
    prepare_shared_data(config=config)


if __name__ == "__main__":
    main()
