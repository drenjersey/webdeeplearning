"""Model loading (once at startup) and dual-model inference engine.

Ketentuan penting:
- Tidak membuat model dummy atau prediksi acak.
- Model dimuat satu kali saat aplikasi dimulai.
- Menggunakan class_indices.json jika tersedia.
- Confidence score bukan akurasi model.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np

from utils.preprocessing import (
    preprocess_for_mobilenetv2,
    preprocess_for_resnet50v2,
)

logger = logging.getLogger(__name__)

DEFAULT_CLASSES = ["Bawor", "DuriHitam", "MusangKing", "SuperTembaga"]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "ResNet50V2": {
        "filename": "ResNet50V2_Durian.keras",
        "preprocess_name": "tf.keras.applications.resnet_v2.preprocess_input",
        "preprocess_fn": preprocess_for_resnet50v2,
    },
    "MobileNetV2": {
        "filename": "MobileNetV2_Durian.keras",
        "preprocess_name": "tf.keras.applications.mobilenet_v2.preprocess_input",
        "preprocess_fn": preprocess_for_mobilenetv2,
    },
}


def _detect_internal_preprocess(keras_path: str) -> bool:
    """Detect whether a .keras archive already embeds a preprocess_input Lambda layer."""
    try:
        with zipfile.ZipFile(keras_path, "r") as zf:
            if "config.json" not in zf.namelist():
                return False
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
        layers = cfg.get("config", {}).get("layers", [])
        for layer in layers:
            cls_name = layer.get("class_name", "")
            lcfg = layer.get("config", {}) or {}
            layer_name = str(lcfg.get("name", "")).lower()
            fn_cfg = lcfg.get("function")
            if cls_name == "Lambda":
                if "preprocess" in layer_name:
                    return True
                if isinstance(fn_cfg, dict) and "preprocess" in str(fn_cfg.get("config", "")).lower():
                    return True
                if isinstance(fn_cfg, str) and "preprocess" in fn_cfg.lower():
                    return True
            if cls_name == "Rescaling":
                return True
    except Exception:
        return False
    return False


def _get_tf_preprocess_callable(model_name: str):
    """Return the raw TensorFlow preprocess_input function for custom_objects."""
    if model_name == "ResNet50V2":
        from tensorflow.keras.applications.resnet_v2 import preprocess_input

        return preprocess_input
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    return preprocess_input


_RANDOM_AUGMENT_CLASSES = {
    "RandomFlip",
    "RandomRotation",
    "RandomZoom",
    "RandomTranslation",
    "RandomContrast",
    "RandomBrightness",
    "RandomCrop",
    "GaussianNoise",
}


def _build_deterministic_inference_model(model: Any, tf: Any) -> Tuple[Any, bool]:
    """Build an inference-only Functional model bypassing Random* augmentation layers.

    Kedua file .keras hasil Colab menyimpan kwargs {'training': True} secara hardcoded
    pada layer RandomFlip / RandomRotation / RandomZoom sehingga prediksi menjadi acak
    di setiap pemanggilan meski gambar input sama persis.

    Returns:
        (inference_model, bypassed_augmentation)
    """
    try:
        layers = list(model.layers)
        if not layers:
            return model, False

        has_random_aug = any(
            layer.__class__.__name__ in _RANDOM_AUGMENT_CLASSES for layer in layers
        )
        if not has_random_aug:
            return model, False

        # Rekonstruksi jalur linear tanpa layer augmentasi & paksa training=False
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        new_input = tf.keras.Input(shape=tuple(input_shape[1:]), name="inference_input")
        x = new_input
        skipped = []
        for layer in layers:
            cls_name = layer.__class__.__name__
            if cls_name == "InputLayer":
                continue
            if cls_name in _RANDOM_AUGMENT_CLASSES:
                skipped.append(layer.name)
                continue
            try:
                x = layer(x, training=False)
            except TypeError:
                x = layer(x)

        det_model = tf.keras.Model(inputs=new_input, outputs=x, name=f"{model.name}_inference")
        logger.info(
            "Built deterministic inference model for %s (bypassed: %s)",
            model.name,
            ", ".join(skipped),
        )
        return det_model, True
    except Exception as exc:
        logger.warning(
            "Could not rebuild deterministic graph for %s (%s); falling back to original model.",
            getattr(model, "name", "unknown"),
            exc,
        )
        return model, False

CLOSED_SET_WARNING = (
    "Model hanya dilatih untuk empat kelas varietas durian (Bawor, DuriHitam, "
    "MusangKing, SuperTembaga). Gambar di luar keempat varietas tersebut atau "
    "bukan citra daun durian tetap dapat menghasilkan prediksi yang tidak tepat "
    "meskipun nilai confidence tampak tinggi."
)


def _ensure_probabilities(raw_output: np.ndarray) -> np.ndarray:
    """Convert raw model output vector into valid softmax probabilities if needed."""
    vec = np.asarray(raw_output, dtype=np.float64).reshape(-1)
    total = float(np.sum(vec))
    in_unit_range = bool(np.all(vec >= -1e-6) and np.all(vec <= 1.0 + 1e-6))
    if in_unit_range and abs(total - 1.0) <= 0.02:
        clipped = np.clip(vec, 0.0, 1.0)
        denom = float(np.sum(clipped))
        return clipped / denom if denom > 0 else clipped

    # Softmax stabil secara numerik jika output berupa logits
    shifted = vec - np.max(vec)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def load_class_indices(config_path: str) -> Tuple[List[str], Dict[str, int], bool, str]:
    """Load class label mapping from config/class_indices.json.

    Supports:
    - {"classes": {"Bawor": 0, ...}, "verified": false, "note": "..."}
    - {"Bawor": 0, "DuriHitam": 1, ...}
    - {"0": "Bawor", "1": "DuriHitam", ...}
    - ["Bawor", "DuriHitam", ...]
    """
    if not os.path.isfile(config_path):
        mapping = {name: idx for idx, name in enumerate(DEFAULT_CLASSES)}
        return (
            list(DEFAULT_CLASSES),
            mapping,
            False,
            "File config/class_indices.json tidak ditemukan; menggunakan urutan default alfabetis.",
        )

    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        mapping = {name: idx for idx, name in enumerate(DEFAULT_CLASSES)}
        return (
            list(DEFAULT_CLASSES),
            mapping,
            False,
            f"Gagal membaca class_indices.json ({exc}); menggunakan urutan default.",
        )

    verified = False
    note = ""

    if isinstance(data, dict) and "classes" in data and isinstance(data["classes"], (dict, list)):
        verified = bool(data.get("verified", False))
        note = str(data.get("note", ""))
        raw_classes = data["classes"]
    else:
        raw_classes = data
        verified = True
        note = "Menggunakan file class_indices.json eksternal."

    index_to_name: Dict[int, str] = {}
    try:
        if isinstance(raw_classes, list):
            for idx, name in enumerate(raw_classes):
                index_to_name[idx] = str(name)
        elif isinstance(raw_classes, dict):
            # Deteksi format {"0": "Bawor"} vs {"Bawor": 0}
            keys_are_ints = len(raw_classes) > 0 and all(
                str(k).isdigit() for k in raw_classes.keys()
            )
            if keys_are_ints:
                for k, v in raw_classes.items():
                    index_to_name[int(k)] = str(v)
            else:
                for name, idx in raw_classes.items():
                    index_to_name[int(idx)] = str(name)
        else:
            mapping = {name: idx for idx, name in enumerate(DEFAULT_CLASSES)}
            return list(DEFAULT_CLASSES), mapping, False, "Format class_indices.json tidak dikenali."
    except (TypeError, ValueError) as exc:
        mapping = {name: idx for idx, name in enumerate(DEFAULT_CLASSES)}
        return (
            list(DEFAULT_CLASSES),
            mapping,
            False,
            f"Nilai indeks dalam class_indices.json tidak valid ({exc}); menggunakan urutan default.",
        )

    if not index_to_name:
        mapping = {name: idx for idx, name in enumerate(DEFAULT_CLASSES)}
        return (
            list(DEFAULT_CLASSES),
            mapping,
            False,
            "File class_indices.json kosong; menggunakan urutan default alfabetis.",
        )

    ordered_names = [index_to_name[i] for i in sorted(index_to_name.keys())]
    name_to_index = {name: idx for idx, name in enumerate(ordered_names)}
    return ordered_names, name_to_index, verified, note


class ModelManager:
    """Singleton manager that loads ResNet50V2 and MobileNetV2 once at startup."""

    def __init__(self, models_dir: str, class_indices_path: str) -> None:
        self.models_dir = models_dir
        self.class_indices_path = class_indices_path
        self._lock = threading.Lock()
        self._loaded_once = False
        self._models: Dict[str, Any] = {}
        self._internal_preprocess: Dict[str, bool] = {}
        self._tf_available = False
        self._tf_version: str | None = None
        self._tf_error: str | None = None

        self.class_names: List[str] = list(DEFAULT_CLASSES)
        self.class_indices: Dict[str, int] = {n: i for i, n in enumerate(DEFAULT_CLASSES)}
        self.class_verified = False
        self.class_note = ""

        self.model_status: Dict[str, Dict[str, Any]] = {}
        self._init_empty_status()

    def _init_empty_status(self) -> None:
        for name, spec in MODEL_SPECS.items():
            full_path = os.path.join(self.models_dir, spec["filename"])
            self.model_status[name] = {
                "name": name,
                "filename": spec["filename"],
                "path": full_path,
                "file_exists": os.path.isfile(full_path),
                "loaded": False,
                "status": "pending",
                "message": "Belum dimuat.",
                "preprocess": spec["preprocess_name"],
                "output_classes": None,
                "input_shape": None,
                "size_mb": None,
                "load_time_seconds": None,
            }

    def load_all_once(self) -> None:
        """Load class mapping and both .keras models once at server startup."""
        with self._lock:
            if self._loaded_once:
                return
            self._loaded_once = True

            (
                self.class_names,
                self.class_indices,
                self.class_verified,
                self.class_note,
            ) = load_class_indices(self.class_indices_path)

            # Periksa ketersediaan file model terlebih dahulu
            any_file_exists = False
            for name, spec in MODEL_SPECS.items():
                full_path = os.path.join(self.models_dir, spec["filename"])
                exists = os.path.isfile(full_path)
                self.model_status[name]["path"] = full_path
                self.model_status[name]["file_exists"] = exists
                if exists:
                    any_file_exists = True
                    size_bytes = os.path.getsize(full_path)
                    self.model_status[name]["size_mb"] = round(
                        size_bytes / (1024 * 1024), 2
                    )
                else:
                    self.model_status[name]["status"] = "missing"
                    self.model_status[name]["message"] = (
                        f"File model '{spec['filename']}' belum ditemukan di folder models/."
                    )

            # Muat TensorFlow secara aman
            try:
                import tensorflow as tf

                self._tf_available = True
                self._tf_version = getattr(tf, "__version__", "unknown")
            except ImportError as exc:
                self._tf_available = False
                self._tf_error = (
                    "TensorFlow belum terpasang di environment Python ini. "
                    "Jalankan 'pip install -r requirements.txt' pada Python 3.10–3.12."
                )
                logger.warning("TensorFlow unavailable: %s", exc)
                for name, info in self.model_status.items():
                    if info["file_exists"]:
                        info["status"] = "tensorflow_missing"
                        info["message"] = self._tf_error
                return
            except Exception as exc:
                self._tf_available = False
                self._tf_error = f"Gagal menginisialisasi TensorFlow: {exc}"
                logger.exception("TensorFlow init error")
                return

            if not any_file_exists:
                logger.info(
                    "Tidak ada file .keras ditemukan di %s. Aplikasi berjalan dalam mode menunggu model.",
                    self.models_dir,
                )
                return

            # Muat masing-masing model satu kali
            for name, spec in MODEL_SPECS.items():
                info = self.model_status[name]
                if not info["file_exists"]:
                    continue

                t0 = time.perf_counter()
                try:
                    has_internal_pp = _detect_internal_preprocess(info["path"])
                    custom_objects = {}
                    if has_internal_pp:
                        custom_objects["preprocess_input"] = _get_tf_preprocess_callable(name)

                    # compile=False mempercepat loading untuk inferensi & menghindari isu custom loss.
                    # safe_mode=False diperlukan di Keras 3 bila model menyimpan Lambda(preprocess_input).
                    raw_model = None
                    try:
                        raw_model = tf.keras.models.load_model(
                            info["path"],
                            compile=False,
                            custom_objects=custom_objects or None,
                            safe_mode=False,
                        )
                    except TypeError:
                        raw_model = tf.keras.models.load_model(
                            info["path"],
                            compile=False,
                            custom_objects=custom_objects or None,
                        )
                    model, bypassed_aug = _build_deterministic_inference_model(raw_model, tf)
                    elapsed = round(time.perf_counter() - t0, 2)

                    output_shape = model.output_shape
                    if isinstance(output_shape, list):
                        output_shape = output_shape[0]
                    num_out = int(output_shape[-1]) if output_shape else 0

                    if num_out != len(self.class_names):
                        info["loaded"] = False
                        info["status"] = "error"
                        info["message"] = (
                            f"Jumlah output model ({num_out}) tidak sesuai dengan jumlah "
                            f"kelas di class_indices.json ({len(self.class_names)})."
                        )
                        logger.error("Model %s class mismatch: %s vs %s", name, num_out, len(self.class_names))
                        continue

                    self._models[name] = model
                    self._internal_preprocess[name] = has_internal_pp
                    info["loaded"] = True
                    info["status"] = "ready"
                    info["message"] = f"Model siap digunakan (dimuat dalam {elapsed} dtk)."
                    info["output_classes"] = num_out
                    info["input_shape"] = str(model.input_shape)
                    info["load_time_seconds"] = elapsed
                    info["internal_preprocess"] = has_internal_pp
                    info["deterministic_inference"] = bypassed_aug
                    if has_internal_pp:
                        info["preprocess"] = f"{spec['preprocess_name']} (internal Lambda)"
                    logger.info(
                        "Loaded model %s in %.2fs (internal_preprocess=%s, bypassed_aug=%s)",
                        name,
                        elapsed,
                        has_internal_pp,
                        bypassed_aug,
                    )
                except Exception as exc:
                    info["loaded"] = False
                    info["status"] = "error"
                    info["message"] = f"Gagal memuat file model ({type(exc).__name__}): {exc}"
                    logger.exception("Failed loading model %s", name)

    def get_status(self) -> Dict[str, Any]:
        loaded_count = sum(1 for m in self.model_status.values() if m["loaded"])
        total_count = len(MODEL_SPECS)
        return {
            "ready": loaded_count == total_count,
            "loaded_count": loaded_count,
            "total_count": total_count,
            "mode": "live" if loaded_count == total_count else ("partial" if loaded_count > 0 else "waiting_models"),
            "tensorflow_available": self._tf_available,
            "tensorflow_version": self._tf_version,
            "tensorflow_error": self._tf_error,
            "class_names": self.class_names,
            "class_indices": self.class_indices,
            "class_verified": self.class_verified,
            "class_note": self.class_note,
            "models": self.model_status,
            "disclaimer": CLOSED_SET_WARNING,
        }

    def predict_both(self, batch_rgb: np.ndarray) -> Dict[str, Any]:
        """Run both loaded models on the same RGB image batch with model-specific preprocessing.

        Raises RuntimeError if one or both models are not loaded.
        """
        missing = [name for name in MODEL_SPECS if name not in self._models]
        if missing:
            missing_files = [MODEL_SPECS[n]["filename"] for n in missing]
            raise RuntimeError(
                "Model belum tersedia untuk inferensi langsung: "
                + ", ".join(missing_files)
                + ". Letakkan kedua file .keras hasil training di folder models/ lalu restart aplikasi."
            )

        results: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            for name, spec in MODEL_SPECS.items():
                model = self._models[name]
                has_internal_pp = self._internal_preprocess.get(name, False)
                if has_internal_pp:
                    # Model sudah memiliki layer Lambda(preprocess_input) di dalamnya;
                    # kirim array RGB float32 rentang [0, 255] agar tidak double-preprocessing!
                    model_input = np.array(batch_rgb, dtype=np.float32, copy=True)
                    preprocess_used = f"{spec['preprocess_name']} (internal Lambda)"
                else:
                    model_input = spec["preprocess_fn"](batch_rgb)
                    preprocess_used = spec["preprocess_name"]

                t0 = time.perf_counter()
                preds_tensor = model(model_input, training=False)
                preds = preds_tensor.numpy() if hasattr(preds_tensor, "numpy") else np.asarray(preds_tensor)
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)

                probs = _ensure_probabilities(preds[0])
                top_idx = int(np.argmax(probs))
                top_label = self.class_names[top_idx]
                top_conf = round(float(probs[top_idx]) * 100.0, 2)

                prob_dict = {
                    cls: round(float(probs[i]) * 100.0, 2)
                    for i, cls in enumerate(self.class_names)
                }
                prob_list = [
                    {
                        "label": cls,
                        "index": i,
                        "probability": round(float(probs[i]) * 100.0, 2),
                    }
                    for i, cls in enumerate(self.class_names)
                ]

                results[name] = {
                    "model_name": name,
                    "predicted_class": top_label,
                    "predicted_index": top_idx,
                    "confidence": top_conf,
                    "probabilities": prob_dict,
                    "probability_breakdown": prob_list,
                    "inference_time_ms": latency_ms,
                    "preprocess_used": preprocess_used,
                }

        comparison = build_comparison(results["ResNet50V2"], results["MobileNetV2"])
        return {
            "predictions": results,
            "comparison": comparison,
            "class_names": self.class_names,
            "class_verified": self.class_verified,
            "disclaimer": CLOSED_SET_WARNING,
        }


def build_comparison(resnet: Dict[str, Any], mobilenet: Dict[str, Any]) -> Dict[str, Any]:
    """Compare predictions from ResNet50V2 and MobileNetV2 accurately.

    Note: Explicitly distinguishes confidence score from model accuracy.
    """
    r_pred = resnet["predicted_class"]
    m_pred = mobilenet["predicted_class"]
    r_conf = float(resnet["confidence"])
    m_conf = float(mobilenet["confidence"])
    agreement = r_pred == m_pred
    diff = round(abs(r_conf - m_conf), 2)

    if diff < 0.01:
        higher_model = "Setara"
    elif r_conf > m_conf:
        higher_model = "ResNet50V2"
    else:
        higher_model = "MobileNetV2"

    if agreement:
        if higher_model == "Setara":
            conclusion = (
                f"Kedua model memberikan prediksi yang sama ({r_pred}) dengan tingkat "
                f"confidence yang setara ({r_conf:.2f}%). Perlu diingat bahwa confidence "
                "menggambarkan keyakinan relatif model terhadap satu citra, bukan akurasi pengujian keseluruhan."
            )
        else:
            conclusion = (
                f"Kedua model memberikan prediksi yang sama ({r_pred}). "
                f"{higher_model} memiliki confidence lebih tinggi sebesar {diff:.2f} poin persen "
                "pada citra ini. Catatan penting: confidence lebih tinggi tidak berarti akurasi "
                "penelitian lebih tinggi — akurasi diukur dari seluruh data testing."
            )
        warning = None
    else:
        conclusion = (
            f"Kedua model memberikan prediksi yang berbeda: ResNet50V2 memprediksi {r_pred} "
            f"({r_conf:.2f}%), sedangkan MobileNetV2 memprediksi {m_pred} ({m_conf:.2f}%). "
            "Diperlukan verifikasi manual pakar atau pemeriksaan kualitas pencahayaan/sudut daun. "
            "Confidence yang lebih tinggi pada satu gambar tidak menjamin model tersebut lebih akurat."
        )
        warning = (
            "Peringatan: Kedua model memberikan prediksi yang berbeda! "
            "Jangan mengandalkan satu nilai confidence saja untuk memastikan varietas."
        )

    return {
        "resnet_prediction": r_pred,
        "mobilenet_prediction": m_pred,
        "resnet_confidence": r_conf,
        "mobilenet_confidence": m_conf,
        "agreement": agreement,
        "agreement_text": (
            "Kedua model memberikan prediksi yang sama."
            if agreement
            else "Kedua model memberikan prediksi yang berbeda."
        ),
        "higher_confidence_model": higher_model,
        "confidence_difference": diff,
        "conclusion": conclusion,
        "warning": warning,
        "confidence_note": (
            "Confidence ≠ Akurasi: Confidence menunjukkan probabilitas softmax untuk satu gambar "
            "input, sedangkan akurasi adalah metrik evaluasi terhadap keseluruhan dataset testing."
        ),
    }
