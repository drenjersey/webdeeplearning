"""Durian Checker — Flask Backend Application.

Implementasi penelitian UAS:
"Perbandingan Kinerja Model ResNet50V2 dan MobileNetV2 pada Klasifikasi
Varietas Durian Berdasarkan Citra Daun Menggunakan Transfer Learning"
"""

from __future__ import annotations

import logging
import os
import socket
from datetime import datetime

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from utils.evaluation import (
    find_colab_images,
    load_dataset_metadata,
    load_evaluation_data,
)
from utils.prediction import CLOSED_SET_WARNING, ModelManager
from utils.preprocessing import (
    MAX_FILE_SIZE_BYTES,
    ImageValidationError,
    validate_and_load_image,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
CONFIG_DIR = os.path.join(BASE_DIR, "config")
STATIC_DIR = os.path.join(BASE_DIR, "static")

CLASS_INDICES_PATH = os.path.join(CONFIG_DIR, "class_indices.json")
MODEL_METRICS_PATH = os.path.join(CONFIG_DIR, "model_metrics.json")
EVAL_DATA_DIR = os.path.join(CONFIG_DIR, "evaluation_data")
DATASET_METADATA_PATH = os.path.join(CONFIG_DIR, "dataset_metadata.json")

APP_INFO = {
    "app_name": "Durian Checker",
    "subtitle": "Klasifikasi Varietas Daun Durian",
    "description": (
        "Aplikasi web untuk mengidentifikasi empat varietas daun durian "
        "(Bawor, DuriHitam, MusangKing, SuperTembaga) menggunakan dua model "
        "Transfer Learning: ResNet50V2 dan MobileNetV2."
    ),
    "title_id": (
        "Perbandingan Kinerja Model ResNet50V2 dan MobileNetV2 pada Klasifikasi "
        "Varietas Durian Berdasarkan Citra Daun Menggunakan Transfer Learning"
    ),
    "parameters": {
        "method": "Transfer Learning (ImageNet)",
        "models": "ResNet50V2 & MobileNetV2",
        "image_size": "224 × 224 px (RGB)",
        "optimizer": "Adam",
        "learning_rate": "0.00005",
        "split": "70% Train / 15% Val / 15% Test",
    },
}

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("durian_checker")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES + (256 * 1024)
app.json.sort_keys = False

# Kedua model dimuat SATU KALI saat aplikasi dimulai
model_manager = ModelManager(MODELS_DIR, CLASS_INDICES_PATH)
model_manager.load_all_once()


def _get_hero_image_url() -> str | None:
    for ext in ("jpg", "jpeg", "png", "webp"):
        fname = f"hero-durian-leaf.{ext}"
        if os.path.isfile(os.path.join(STATIC_DIR, "images", fname)):
            return f"/static/images/{fname}"
    return None


@app.context_processor
def inject_globals():
    status = model_manager.get_status()
    return {
        "research": APP_INFO,
        "model_status": status,
        "closed_set_warning": CLOSED_SET_WARNING,
        "hero_image_url": _get_hero_image_url(),
        "current_year": datetime.now().year,
    }


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# ---------------------------------------------------------------------------
# Template Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    eval_data = load_evaluation_data(
        MODEL_METRICS_PATH, EVAL_DATA_DIR, model_manager.class_names
    )
    dataset_data = load_dataset_metadata(DATASET_METADATA_PATH, STATIC_DIR)
    return render_template(
        "index.html",
        active_page="home",
        eval_data=eval_data,
        dataset_data=dataset_data,
    )


@app.route("/classification")
def classification():
    return render_template("classification.html", active_page="classification")


@app.route("/public-testing")
def public_testing():
    return render_template("public_testing.html", active_page="public_testing")


@app.route("/hasil-uji")
def hasil_uji():
    eval_data = load_evaluation_data(
        MODEL_METRICS_PATH, EVAL_DATA_DIR, model_manager.class_names
    )
    dataset_data = load_dataset_metadata(DATASET_METADATA_PATH, STATIC_DIR)
    colab_images = find_colab_images(STATIC_DIR)
    return render_template(
        "hasil_uji.html",
        active_page="hasil_uji",
        eval_data=eval_data,
        dataset_data=dataset_data,
        colab_images=colab_images,
    )


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(model_manager.get_status())


@app.route("/api/evaluation", methods=["GET"])
def api_evaluation():
    data = load_evaluation_data(
        MODEL_METRICS_PATH, EVAL_DATA_DIR, model_manager.class_names
    )
    return jsonify(data)


@app.route("/api/dataset", methods=["GET"])
def api_dataset():
    data = load_dataset_metadata(DATASET_METADATA_PATH, STATIC_DIR)
    return jsonify(data)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Classify one uploaded leaf image using both ResNet50V2 and MobileNetV2."""
    if "image" not in request.files:
        return (
            jsonify(
                {
                    "error": "Field file 'image' tidak ditemukan dalam permintaan.",
                    "code": "MISSING_FILE",
                }
            ),
            400,
        )

    file_storage = request.files["image"]
    try:
        batch_rgb, img_meta = validate_and_load_image(file_storage)
    except ImageValidationError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400

    status = model_manager.get_status()
    if not status["ready"]:
        missing_models = [
            info["filename"]
            for info in status["models"].values()
            if not info["loaded"]
        ]
        return (
            jsonify(
                {
                    "error": (
                        "Model belum siap digunakan untuk prediksi langsung. "
                        f"File model yang belum termuat: {', '.join(missing_models)}."
                    ),
                    "code": "MODEL_NOT_READY",
                    "image_info": img_meta,
                    "model_status": status,
                    "hint": (
                        "Pastikan file ResNet50V2_Durian.keras dan MobileNetV2_Durian.keras "
                        "ada di folder models/ lalu restart Flask (python app.py)."
                    ),
                }
            ),
            503,
        )

    try:
        result = model_manager.predict_both(batch_rgb)
    except RuntimeError as exc:
        return jsonify({"error": str(exc), "code": "MODEL_NOT_READY"}), 503
    except Exception as exc:
        logger.exception("Inference error")
        return (
            jsonify(
                {
                    "error": f"Terjadi kesalahan saat inferensi model: {type(exc).__name__}: {exc}",
                    "code": "INFERENCE_ERROR",
                }
            ),
            500,
        )

    result["image_info"] = img_meta
    result["timestamp"] = datetime.now().isoformat(timespec="seconds")
    return jsonify(result)


@app.route("/api/public-test-slot", methods=["POST"])
def api_public_test_slot():
    """Classify one slot of the 6-image external validation test."""
    if "image" not in request.files:
        return jsonify({"error": "File gambar tidak ditemukan.", "code": "MISSING_FILE"}), 400

    true_label = (request.form.get("true_label") or "").strip()
    if true_label not in model_manager.class_names:
        return (
            jsonify(
                {
                    "error": (
                        f"Label sebenarnya '{true_label}' tidak valid. "
                        f"Gunakan salah satu: {', '.join(model_manager.class_names)}."
                    ),
                    "code": "INVALID_LABEL",
                }
            ),
            400,
        )

    try:
        batch_rgb, img_meta = validate_and_load_image(request.files["image"])
    except ImageValidationError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400

    status = model_manager.get_status()
    if not status["ready"]:
        return (
            jsonify(
                {
                    "error": (
                        "Pengujian eksternal membutuhkan kedua model .keras yang telah dimuat. "
                        "Sistem tidak menggunakan prediksi acak/dummy."
                    ),
                    "code": "MODEL_NOT_READY",
                    "image_info": img_meta,
                }
            ),
            503,
        )

    try:
        result = model_manager.predict_both(batch_rgb)
    except Exception as exc:
        logger.exception("Public test slot inference error")
        return jsonify({"error": f"Gagal memproses prediksi: {exc}", "code": "INFERENCE_ERROR"}), 500

    resnet = result["predictions"]["ResNet50V2"]
    mobilenet = result["predictions"]["MobileNetV2"]

    return jsonify(
        {
            "true_label": true_label,
            "image_info": img_meta,
            "predictions": result["predictions"],
            "comparison": result["comparison"],
            "evaluation": {
                "ResNet50V2_correct": resnet["predicted_class"] == true_label,
                "MobileNetV2_correct": mobilenet["predicted_class"] == true_label,
            },
            "note": (
                "Hasil uji coba eksternal terbatas (bukan akurasi testing resmi penelitian)."
            ),
        }
    )


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return (
        jsonify(
            {
                "error": "Ukuran file melebihi batas maksimum 10 MB.",
                "code": "FILE_TOO_LARGE",
            }
        ),
        413,
    )


@app.errorhandler(404)
def handle_not_found(_err):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint tidak ditemukan.", "code": "NOT_FOUND"}), 404
    eval_data = load_evaluation_data(
        MODEL_METRICS_PATH, EVAL_DATA_DIR, model_manager.class_names
    )
    dataset_data = load_dataset_metadata(DATASET_METADATA_PATH, STATIC_DIR)
    return (
        render_template(
            "index.html",
            active_page="home",
            eval_data=eval_data,
            dataset_data=dataset_data,
        ),
        404,
    )


def _find_available_port(host: str, preferred_ports: list[int]) -> int:
    for candidate in preferred_ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_ports[0]


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    env_port = os.environ.get("FLASK_PORT")
    if env_port:
        port = int(env_port)
    else:
        port = _find_available_port(host, [5050, 8000, 8080, 5001, 5000])
    # use_reloader=False agar kedua model .keras tidak dimuat dua kali
    print(f"\n  Durian Checker berjalan di http://{host}:{port}\n")
    app.run(host=host, port=port, debug=False, use_reloader=False)
