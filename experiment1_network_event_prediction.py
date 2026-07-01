from __future__ import annotations

import argparse
import ipaddress
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


RANDOM_STATE = 42


def make_one_hot_encoder() -> OneHotEncoder:
    """Build a version-compatible OneHotEncoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def clean_text_value(value: object) -> object:
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        if value in {"", " ", "null", "NULL", "None", "nan"}:
            return np.nan
    return value


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def is_private_ip(value: object) -> int:
    try:
        return int(ipaddress.ip_address(str(value).strip()).is_private)
    except Exception:
        return 0


def ip_prefix(value: object, parts: int) -> str:
    try:
        ip = ipaddress.ip_address(str(value).strip())
        if ip.version != 4:
            return "unknown"
        pieces = str(ip).split(".")
        return ".".join(pieces[:parts])
    except Exception:
        return "unknown"


def common_port(value: object) -> int:
    port = pd.to_numeric(value, errors="coerce")
    if pd.isna(port):
        return 0
    return int(int(port) in {20, 21, 22, 23, 25, 53, 80, 110, 143, 443, 445, 3306, 3389, 5432, 6379, 7001, 7002, 8000, 8080})


def read_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, encoding="gb18030", low_memory=False)
    if hasattr(df, "map"):
        return df.map(clean_text_value)
    return df.applymap(clean_text_value)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    target_col = "事件类型"
    if target_col not in df.columns:
        raise ValueError(f"cannot find target column: {target_col}")

    df = df.dropna(subset=[target_col]).copy()
    y = df[target_col].astype(str)

    features = pd.DataFrame(index=df.index)

    categorical_candidates = [
        "事件等级",
        "设备类型",
        "操作",
        "结果",
        "响应",
        "事件原始等级",
        "网络协议",
        "网络应用协议",
        "设备名称",
        "日志类型",
        "备用字符串1",
        "备用字符串2",
    ]
    categorical_cols: list[str] = []
    for col in categorical_candidates:
        if col in df.columns:
            features[col] = df[col].fillna("missing").astype(str)
            categorical_cols.append(col)

    numeric_cols: list[str] = []
    for col in ["源端口", "目的端口", "发送流量", "接收流量", "事件归并数目", "监控数值"]:
        if col in df.columns:
            features[col] = safe_numeric(df[col]).fillna(-1)
            numeric_cols.append(col)

    for col in ["源端口", "目的端口"]:
        if col in df.columns:
            new_col = f"{col}_is_common"
            features[new_col] = df[col].map(common_port)
            numeric_cols.append(new_col)

    for col in ["源IP地址", "目的IP地址", "设备IP地址"]:
        if col in df.columns:
            private_col = f"{col}_is_private"
            prefix2_col = f"{col}_prefix2"
            features[private_col] = df[col].map(is_private_ip)
            features[prefix2_col] = df[col].map(lambda value: ip_prefix(value, 2))
            numeric_cols.append(private_col)
            categorical_cols.append(prefix2_col)

    for col in ["事件接收时间", "事件产生时间"]:
        if col in df.columns:
            dt = pd.to_datetime(df[col], errors="coerce")
            hour_col = f"{col}_hour"
            weekday_col = f"{col}_weekday"
            features[hour_col] = dt.dt.hour.fillna(-1)
            features[weekday_col] = dt.dt.dayofweek.fillna(-1)
            numeric_cols.extend([hour_col, weekday_col])

    features[categorical_cols] = features[categorical_cols].fillna("missing").astype(str)
    features[numeric_cols] = features[numeric_cols].fillna(-1)
    return features, y, categorical_cols, numeric_cols


def make_preprocessor(categorical_cols: list[str], numeric_cols: list[str], scaler: str) -> ColumnTransformer:
    if scaler == "standard":
        numeric_transformer = StandardScaler()
    elif scaler == "minmax":
        numeric_transformer = MinMaxScaler()
    else:
        raise ValueError(f"unknown scaler: {scaler}")

    return ColumnTransformer(
        transformers=[
            ("categorical", make_one_hot_encoder(), categorical_cols),
            ("numeric", numeric_transformer, numeric_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def macro_metrics(y_true: Iterable[str], y_pred: Iterable[str]) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def save_data_overview(df: pd.DataFrame, y: pd.Series, output_dir: Path) -> None:
    overview = pd.DataFrame(
        {
            "column": df.columns,
            "missing_rate": [df[col].isna().mean() for col in df.columns],
            "unique_count": [df[col].nunique(dropna=False) for col in df.columns],
        }
    )
    overview.sort_values(["missing_rate", "unique_count"], ascending=[False, False]).to_csv(
        output_dir / "data_overview.csv", index=False, encoding="utf-8-sig"
    )
    y.value_counts().rename_axis("event_type").reset_index(name="count").to_csv(
        output_dir / "label_distribution.csv", index=False, encoding="utf-8-sig"
    )


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[int],
    display_labels: Iterable[str],
    output_path: Path,
) -> None:
    for font_name in ["Microsoft YaHei", "Noto Sans SC", "SimHei", "SimSun"]:
        plt.rcParams["font.sans-serif"] = [font_name]
        break
    plt.rcParams["axes.unicode_minus"] = False

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig_width = max(10, len(labels) * 0.55)
    fig_height = max(8, len(labels) * 0.55)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(display_labels))
    display.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Random Forest Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_experiment(data_path: Path, output_dir: Path, cv_sample_size: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = read_data(data_path)
    X, y_labels, categorical_cols, numeric_cols = build_features(raw_df)
    save_data_overview(raw_df, y_labels, output_dir)

    label_encoder = LabelEncoder()
    y = pd.Series(label_encoder.fit_transform(y_labels), index=y_labels.index, name="event_type_id")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=1 / 3,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    standard_preprocessor = make_preprocessor(categorical_cols, numeric_cols, "standard")
    minmax_preprocessor = make_preprocessor(categorical_cols, numeric_cols, "minmax")

    models: dict[str, Pipeline] = {
        "ComplementNB": Pipeline(
            [
                ("preprocess", minmax_preprocessor),
                ("model", ComplementNB()),
            ]
        ),
        "DecisionTree": Pipeline(
            [
                ("preprocess", standard_preprocessor),
                ("model", DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=5, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("preprocess", standard_preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=120,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "MLP_ANN": Pipeline(
            [
                ("preprocess", standard_preprocessor),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        solver="adam",
                        alpha=0.0005,
                        batch_size=256,
                        learning_rate_init=0.001,
                        max_iter=80,
                        early_stopping=True,
                        n_iter_no_change=8,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    metrics_rows: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}
    for model_name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        predictions[model_name] = y_pred
        row = {"model": model_name, **macro_metrics(y_test, y_pred)}
        metrics_rows.append(row)
        report = classification_report(
            y_test,
            y_pred,
            labels=list(range(len(label_encoder.classes_))),
            target_names=label_encoder.classes_,
            zero_division=0,
        )
        (output_dir / f"{model_name}_classification_report.txt").write_text(report, encoding="utf-8")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("f1_macro", ascending=False)
    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False, encoding="utf-8-sig")

    best_model_name = metrics_df.iloc[0]["model"]
    best_pred = predictions[str(best_model_name)]
    labels = list(range(len(label_encoder.classes_)))
    plot_confusion_matrix(
        y_test,
        best_pred,
        labels,
        label_encoder.classes_,
        output_dir / f"{best_model_name}_confusion_matrix.png",
    )

    robustness_info: dict[str, object] = {
        "rounds": 10,
        "cv_model": "RandomForest",
        "sample_size": min(cv_sample_size, len(X)) if cv_sample_size > 0 else len(X),
        "method": "10 repeated stratified 2/3 train and 1/3 test splits",
    }
    if cv_sample_size > 0:
        if len(X) > cv_sample_size:
            _, X_robust, _, y_robust = train_test_split(
                X,
                y,
                test_size=cv_sample_size,
                random_state=RANDOM_STATE,
                stratify=y,
            )
        else:
            X_robust, y_robust = X, y

        scores: list[float] = []
        for round_id in range(10):
            X_round_train, X_round_test, y_round_train, y_round_test = train_test_split(
                X_robust,
                y_robust,
                test_size=1 / 3,
                random_state=RANDOM_STATE + round_id,
                stratify=y_robust,
            )
            round_pipeline = Pipeline(
                [
                    ("preprocess", standard_preprocessor),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=80,
                            class_weight="balanced_subsample",
                            n_jobs=-1,
                            random_state=RANDOM_STATE + round_id,
                        ),
                    ),
                ]
            )
            round_pipeline.fit(X_round_train, y_round_train)
            round_pred = round_pipeline.predict(X_round_test)
            scores.append(f1_score(y_round_test, round_pred, average="macro", zero_division=0))

        scores_array = np.array(scores)
        robustness_info.update(
            {
                "f1_macro_scores": scores_array.round(6).tolist(),
                "f1_macro_mean": float(scores_array.mean()),
                "f1_macro_std": float(scores_array.std()),
            }
        )
        pd.DataFrame({"round": range(1, 11), "f1_macro": scores_array}).to_csv(
            output_dir / "random_forest_10rounds.csv", index=False, encoding="utf-8-sig"
        )

    summary = {
        "data_path": str(data_path),
        "raw_shape": list(raw_df.shape),
        "feature_shape": list(X.shape),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "target": "事件类型",
        "label_mapping": {int(i): label for i, label in enumerate(label_encoder.classes_)},
        "excluded_high_risk_fields": ["事件名称", "事件原始内容", "请求内容", "事件内容摘要"],
        "categorical_features": categorical_cols,
        "numeric_features": numeric_cols,
        "best_model": str(best_model_name),
        "best_metrics": metrics_df.iloc[0].to_dict(),
        "robustness_validation": robustness_info,
    }
    (output_dir / "experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Experiment finished.")
    print(metrics_df.to_string(index=False))
    print(f"Best model: {best_model_name}")
    if "f1_macro_mean" in robustness_info:
        print(
            "RandomForest 10-round macro-F1: "
            f"{robustness_info['f1_macro_mean']:.4f} ± {robustness_info['f1_macro_std']:.4f}"
        )
    print(f"Outputs saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1: network event type prediction")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data") / "第一个实验数据event.csv",
        help="Path to the event CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results") / "experiment1",
        help="Directory used to save metrics, reports, and figures.",
    )
    parser.add_argument(
        "--cv-sample-size",
        type=int,
        default=30000,
        help="Sample size for 10-fold robustness validation. Set 0 to skip CV.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args.data, args.output_dir, args.cv_sample_size)
