from __future__ import annotations

import argparse
import csv
import ipaddress
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RANDOM_STATE = 42


def clean_text(value: str | None) -> str:
    if value is None:
        return "missing"
    value = value.strip()
    if value in {"", " ", "null", "NULL", "None", "nan"}:
        return "missing"
    return value


def to_float(value: str | None, default: float = -1.0) -> float:
    try:
        value = clean_text(value)
        if value == "missing":
            return default
        return float(value)
    except Exception:
        return default


def is_private_ip(value: str | None) -> int:
    try:
        return int(ipaddress.ip_address(clean_text(value)).is_private)
    except Exception:
        return 0


def ip_prefix(value: str | None, parts: int = 2) -> str:
    try:
        ip = ipaddress.ip_address(clean_text(value))
        if ip.version != 4:
            return "unknown"
        return ".".join(str(ip).split(".")[:parts])
    except Exception:
        return "unknown"


def common_port(value: str | None) -> int:
    try:
        port = int(float(clean_text(value)))
    except Exception:
        return 0
    return int(port in {20, 21, 22, 23, 25, 53, 80, 110, 143, 443, 445, 3306, 3389, 5432, 6379, 7001, 7002, 8000, 8080})


def hour_from_time(value: str | None) -> int:
    text = clean_text(value)
    if text == "missing":
        return -1
    for sep in [" ", "T"]:
        if sep in text:
            text = text.split(sep, 1)[1]
            break
    if ":" in text:
        try:
            return int(text.split(":", 1)[0])
        except Exception:
            return -1
    return -1


def build_feature_dict(row: dict[str, str]) -> dict[str, object]:
    feature: dict[str, object] = {}
    categorical_cols = [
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
    numeric_cols = ["源端口", "目的端口", "发送流量", "接收流量", "事件归并数目", "监控数值"]

    for col in categorical_cols:
        if col in row:
            feature[col] = clean_text(row.get(col))
    for col in numeric_cols:
        if col in row:
            feature[col] = to_float(row.get(col))

    for col in ["源端口", "目的端口"]:
        if col in row:
            feature[f"{col}_is_common"] = common_port(row.get(col))

    for col in ["源IP地址", "目的IP地址", "设备IP地址"]:
        if col in row:
            feature[f"{col}_is_private"] = is_private_ip(row.get(col))
            feature[f"{col}_prefix2"] = ip_prefix(row.get(col))

    for col in ["事件接收时间", "事件产生时间"]:
        if col in row:
            feature[f"{col}_hour"] = hour_from_time(row.get(col))

    return feature


def load_features(data_path: Path) -> tuple[list[dict[str, object]], list[str]]:
    features: list[dict[str, object]] = []
    labels: list[str] = []
    with data_path.open("r", encoding="gb18030", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = clean_text(row.get("事件类型"))
            if label == "missing":
                continue
            features.append(build_feature_dict(row))
            labels.append(label)
    return features, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Random Forest feature importance for experiment 1.")
    parser.add_argument("--data", type=Path, default=Path("data") / "第一个实验数据event.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("results") / "experiment1")
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    features, y_labels = load_features(args.data)
    y = LabelEncoder().fit_transform(y_labels)
    vectorizer = DictVectorizer(sparse=True)
    X = vectorizer.fit_transform(features)

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=1 / 3,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=120,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    importance_rows = sorted(
        zip(vectorizer.get_feature_names_out(), model.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    with (args.output_dir / "random_forest_feature_importance.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "importance"])
        writer.writerows(importance_rows)

    top_rows = list(reversed(importance_rows[: args.top_n]))
    top_features = [row[0] for row in top_rows]
    top_importance = [row[1] for row in top_rows]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top_features, top_importance, color="#3b6ea8")
    ax.set_xlabel("Importance")
    ax.set_title(f"Random Forest Top {args.top_n} Feature Importance")
    fig.tight_layout()
    fig.savefig(args.output_dir / "RandomForest_feature_importance_top20.png", dpi=180)
    plt.close(fig)

    print(f"Saved feature importance to {args.output_dir}")


if __name__ == "__main__":
    main()
