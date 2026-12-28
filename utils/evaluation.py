"""Evaluation metrics and dataset metadata loader using JSON and Pandas CSV.

Menjamin tidak ada angka eksperimen palsu: setiap data yang belum tersedia
tetap bernilai None sehingga antarmuka menampilkan 'Data evaluasi belum diimpor'.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from utils.preprocessing import find_sample_image_url


def _normalize_metric(value: Any) -> Optional[float]:
    """Normalize metric values (0-1 or 0-100) into percentage 0-100 rounded to 2 decimals."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num < 0:
        return None
    if num <= 1.0:
        return round(num * 100.0, 2)
    return round(num, 2)


def _format_duration(seconds: Any, display: Any = None) -> Optional[str]:
    if display not in (None, ""):
        return str(display)
    if seconds is None or (isinstance(seconds, float) and pd.isna(seconds)):
        return None
    try:
        sec = float(seconds)
    except (TypeError, ValueError):
        return str(seconds)
    if sec < 60:
        return f"{sec:.1f} dtk"
    mins = int(sec // 60)
    rem = int(round(sec % 60))
    return f"{mins}m {rem:02d}s"


def _parse_history_csv(csv_path: str) -> Optional[Dict[str, List[Any]]]:
    if not os.path.isfile(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    if df.empty:
        return None

    col_map = {c.strip().lower(): c for c in df.columns}
    acc_col = col_map.get("accuracy") or col_map.get("train_accuracy") or col_map.get("acc")
    val_acc_col = col_map.get("val_accuracy") or col_map.get("val_acc")
    loss_col = col_map.get("loss") or col_map.get("train_loss")
    val_loss_col = col_map.get("val_loss")
    epoch_col = col_map.get("epoch")

    if not any([acc_col, val_acc_col, loss_col, val_loss_col]):
        return None

    epochs = (
        [int(x) for x in df[epoch_col].tolist()]
        if epoch_col
        else list(range(1, len(df) + 1))
    )

    def _safe_list(col: Optional[str], as_percent: bool = False) -> List[Optional[float]]:
        if not col:
            return []
        out: List[Optional[float]] = []
        for v in df[col].tolist():
            if pd.isna(v):
                out.append(None)
            elif as_percent:
                out.append(_normalize_metric(v))
            else:
                out.append(round(float(v), 4))
        return out

    return {
        "epochs": epochs,
        "train_accuracy": _safe_list(acc_col, as_percent=True),
        "val_accuracy": _safe_list(val_acc_col, as_percent=True),
        "train_loss": _safe_list(loss_col, as_percent=False),
        "val_loss": _safe_list(val_loss_col, as_percent=False),
    }


def _parse_confusion_matrix_csv(csv_path: str) -> Optional[List[List[int]]]:
    if not os.path.isfile(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            return None
        # Jika kolom pertama berupa string label kelas, jadikan index
        if not pd.api.types.is_numeric_dtype(df.iloc[:, 0]):
            df = df.set_index(df.columns[0])
        numeric_df = df.apply(pd.to_numeric, errors="coerce")
        if numeric_df.isna().all().all():
            return None
        matrix = numeric_df.fillna(0).astype(int).values.tolist()
        if len(matrix) >= 2 and len(matrix) == len(matrix[0]):
            return matrix
        return None
    except Exception:
        return None


def load_evaluation_data(
    metrics_json_path: str,
    eval_data_dir: str,
    class_names: List[str],
) -> Dict[str, Any]:
    """Load real model evaluation data from JSON and optional CSV files in evaluation_data/."""
    base: Dict[str, Any] = {
        "status": "not_imported",
        "has_any_data": False,
        "source": None,
        "notes": None,
        "last_updated": None,
        "class_names": class_names,
        "models": {
            "ResNet50V2": {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "training_time_seconds": None,
                "training_time_display": None,
                "confusion_matrix": None,
                "classification_report": None,
                "history": {
                    "epochs": [],
                    "train_accuracy": [],
                    "val_accuracy": [],
                    "train_loss": [],
                    "val_loss": [],
                },
            },
            "MobileNetV2": {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "training_time_seconds": None,
                "training_time_display": None,
                "confusion_matrix": None,
                "classification_report": None,
                "history": {
                    "epochs": [],
                    "train_accuracy": [],
                    "val_accuracy": [],
                    "train_loss": [],
                    "val_loss": [],
                },
            },
        },
        "sources_detected": [],
    }

    # 1. Baca config/model_metrics.json
    if os.path.isfile(metrics_json_path):
        try:
            with open(metrics_json_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            base["notes"] = raw.get("notes")
            base["last_updated"] = raw.get("last_updated")
            if raw.get("source"):
                base["source"] = raw["source"]

            raw_models = raw.get("models", {})
            for mname in ("ResNet50V2", "MobileNetV2"):
                rm = raw_models.get(mname, {})
                if not isinstance(rm, dict):
                    continue
                target = base["models"][mname]
                acc = _normalize_metric(rm.get("accuracy"))
                prec = _normalize_metric(rm.get("precision"))
                rec = _normalize_metric(rm.get("recall"))
                f1 = _normalize_metric(rm.get("f1_score"))
                t_sec = rm.get("training_time_seconds")
                t_disp = _format_duration(t_sec, rm.get("training_time_display"))

                if any(v is not None for v in (acc, prec, rec, f1, t_disp)):
                    base["sources_detected"].append(f"model_metrics.json ({mname})")

                target["accuracy"] = acc
                target["precision"] = prec
                target["recall"] = rec
                target["f1_score"] = f1
                target["training_time_seconds"] = t_sec
                target["training_time_display"] = t_disp

                cm = rm.get("confusion_matrix")
                if isinstance(cm, list) and len(cm) > 0:
                    target["confusion_matrix"] = cm
                    base["sources_detected"].append(f"confusion_matrix JSON ({mname})")

                if rm.get("classification_report"):
                    target["classification_report"] = rm.get("classification_report")

                hist = rm.get("history")
                if isinstance(hist, dict) and hist.get("epochs"):
                    target["history"] = {
                        "epochs": hist.get("epochs", []),
                        "train_accuracy": [
                            _normalize_metric(v) for v in hist.get("train_accuracy", [])
                        ],
                        "val_accuracy": [
                            _normalize_metric(v) for v in hist.get("val_accuracy", [])
                        ],
                        "train_loss": hist.get("train_loss", []),
                        "val_loss": hist.get("val_loss", []),
                    }
                    base["sources_detected"].append(f"training_history JSON ({mname})")
        except Exception:
            pass

    # 2. Baca file CSV opsional di config/evaluation_data/ dengan Pandas
    if os.path.isdir(eval_data_dir):
        summary_csv = os.path.join(eval_data_dir, "evaluation_summary.csv")
        if os.path.isfile(summary_csv):
            try:
                df = pd.read_csv(summary_csv)
                col_map = {c.strip().lower(): c for c in df.columns}
                model_col = col_map.get("model")
                summary_loaded = False
                if model_col:
                    for _, row in df.iterrows():
                        raw_name = str(row[model_col]).strip().lower()
                        canonical = None
                        if "resnet" in raw_name:
                            canonical = "ResNet50V2"
                        elif "mobilenet" in raw_name:
                            canonical = "MobileNetV2"
                        if not canonical:
                            continue
                        target = base["models"][canonical]
                        row_used = False
                        if "accuracy" in col_map and target["accuracy"] is None:
                            target["accuracy"] = _normalize_metric(row[col_map["accuracy"]])
                            row_used = row_used or target["accuracy"] is not None
                        if "precision" in col_map and target["precision"] is None:
                            target["precision"] = _normalize_metric(row[col_map["precision"]])
                            row_used = row_used or target["precision"] is not None
                        if "recall" in col_map and target["recall"] is None:
                            target["recall"] = _normalize_metric(row[col_map["recall"]])
                            row_used = row_used or target["recall"] is not None
                        f1_key = col_map.get("f1_score") or col_map.get("f1-score") or col_map.get("f1")
                        if f1_key and target["f1_score"] is None:
                            target["f1_score"] = _normalize_metric(row[f1_key])
                            row_used = row_used or target["f1_score"] is not None
                        time_key = (
                            col_map.get("training_time")
                            or col_map.get("training_time_seconds")
                            or col_map.get("training_time_display")
                        )
                        if time_key and target["training_time_display"] is None:
                            val = row[time_key]
                            if not pd.isna(val):
                                target["training_time_display"] = _format_duration(val)
                                row_used = row_used or target["training_time_display"] is not None
                        if row_used:
                            summary_loaded = True
                    if summary_loaded:
                        base["sources_detected"].append("evaluation_summary.csv")
            except Exception:
                pass

        for mname, prefix in (("ResNet50V2", "resnet50v2"), ("MobileNetV2", "mobilenetv2")):
            hist_csv = os.path.join(eval_data_dir, f"{prefix}_history.csv")
            parsed_hist = _parse_history_csv(hist_csv)
            if parsed_hist and not base["models"][mname]["history"]["epochs"]:
                base["models"][mname]["history"] = parsed_hist
                base["sources_detected"].append(f"{prefix}_history.csv")

            cm_csv = os.path.join(eval_data_dir, f"confusion_matrix_{prefix}.csv")
            parsed_cm = _parse_confusion_matrix_csv(cm_csv)
            if parsed_cm and not base["models"][mname]["confusion_matrix"]:
                base["models"][mname]["confusion_matrix"] = parsed_cm
                base["sources_detected"].append(f"confusion_matrix_{prefix}.csv")

    # Tentukan apakah ada data evaluasi aktual
    has_data = False
    for mname in ("ResNet50V2", "MobileNetV2"):
        m = base["models"][mname]
        if (
            any(
                m[k] is not None
                for k in ("accuracy", "precision", "recall", "f1_score", "training_time_display")
            )
            or bool(m["confusion_matrix"])
            or bool(m["history"]["epochs"])
        ):
            has_data = True
            break

    base["has_any_data"] = has_data
    base["status"] = "imported" if has_data else "not_imported"
    base["sources_detected"] = sorted(set(base["sources_detected"]))
    return base


def load_dataset_metadata(metadata_json_path: str, static_dir: str) -> Dict[str, Any]:
    """Load real dataset counts and attach optional sample leaf image URLs."""
    default_varieties = [
        {"name": "Bawor", "display_name": "Bawor", "code": "BW", "train": None, "validation": None, "test": None, "total": None},
        {"name": "DuriHitam", "display_name": "DuriHitam", "code": "DH", "train": None, "validation": None, "test": None, "total": None},
        {"name": "MusangKing", "display_name": "MusangKing", "code": "MK", "train": None, "validation": None, "test": None, "total": None},
        {"name": "SuperTembaga", "display_name": "SuperTembaga", "code": "ST", "train": None, "validation": None, "test": None, "total": None},
    ]

    data: Dict[str, Any] = {
        "status": "not_imported",
        "has_counts": False,
        "source": None,
        "split_ratio": {"training": 70, "validation": 15, "testing": 15},
        "notes": None,
        "varieties": default_varieties,
        "totals": {"train": None, "validation": None, "test": None, "grand_total": None},
    }

    if os.path.isfile(metadata_json_path):
        try:
            with open(metadata_json_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            data["source"] = raw.get("source")
            data["notes"] = raw.get("notes")
            if isinstance(raw.get("split_ratio"), dict):
                data["split_ratio"] = raw["split_ratio"]
            if isinstance(raw.get("varieties"), list) and raw["varieties"]:
                data["varieties"] = raw["varieties"]
        except Exception:
            pass

    sum_train = 0
    sum_val = 0
    sum_test = 0
    sum_total = 0
    any_count = False
    all_have_train = True
    all_have_val = True
    all_have_test = True

    for item in data["varieties"]:
        t = item.get("train")
        v = item.get("validation")
        te = item.get("test")
        tot = item.get("total")

        if tot is None and all(isinstance(x, (int, float)) for x in (t, v, te)):
            tot = int(t) + int(v) + int(te)
            item["total"] = tot

        if any(x is not None for x in (t, v, te, tot)):
            any_count = True

        if isinstance(t, (int, float)):
            sum_train += int(t)
        else:
            all_have_train = False

        if isinstance(v, (int, float)):
            sum_val += int(v)
        else:
            all_have_val = False

        if isinstance(te, (int, float)):
            sum_test += int(te)
        else:
            all_have_test = False

        if isinstance(tot, (int, float)):
            sum_total += int(tot)

        item["sample_image"] = find_sample_image_url(item["name"], static_dir)

    data["has_counts"] = any_count
    data["status"] = "imported" if any_count else "not_imported"
    if any_count:
        data["totals"] = {
            "train": sum_train if all_have_train else None,
            "validation": sum_val if all_have_val else None,
            "test": sum_test if all_have_test else None,
            "grand_total": sum_total if sum_total > 0 else None,
        }

    return data


def find_colab_images(static_dir: str) -> Dict[str, Optional[str]]:
    """Find optional exported Matplotlib/Google Colab plot images in static/images/colab/."""
    colab_dir = os.path.join(static_dir, "images", "colab")
    slots = [
        "dataset_samples",
        "resnet50v2_curve",
        "mobilenetv2_curve",
        "resnet50v2_cm",
        "mobilenetv2_cm",
        "comparison_chart",
    ]
    found: Dict[str, Optional[str]] = {k: None for k in slots}
    if not os.path.isdir(colab_dir):
        return found
    for key in slots:
        for ext in ("png", "jpg", "jpeg", "webp"):
            candidate = os.path.join(colab_dir, f"{key}.{ext}")
            if os.path.isfile(candidate):
                found[key] = f"/static/images/colab/{key}.{ext}"
                break
    return found
