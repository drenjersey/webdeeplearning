"""Image validation and model-specific preprocessing utilities.

Sesuai konfigurasi penelitian:
- Ukuran citra: 224 x 224 piksel
- Format warna: RGB (3 channel)
- ResNet50V2: tf.keras.applications.resnet_v2.preprocess_input
- MobileNetV2: tf.keras.applications.mobilenet_v2.preprocess_input
- Tidak menyimpan file gambar pengguna secara permanen (diproses di memori).
"""

from __future__ import annotations

import io
import os
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
TARGET_SIZE: Tuple[int, int] = (224, 224)

# Batas piksel wajar untuk mencegah decompression bomb
Image.MAX_IMAGE_PIXELS = 40_000_000


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


def get_extension(filename: str) -> str:
    safe_name = secure_filename(filename or "")
    if "." not in safe_name:
        return ""
    return safe_name.rsplit(".", 1)[1].lower()


def validate_and_load_image(file_storage: FileStorage) -> Tuple[np.ndarray, dict]:
    """Validate an uploaded Flask FileStorage and return base RGB batch array.

    Returns:
        batch_rgb: np.ndarray with shape (1, 224, 224, 3), dtype float32, range [0, 255].
        metadata: dict containing sanitized filename, dimensions, format, and size.
    """
    if file_storage is None or not file_storage.filename:
        raise ImageValidationError("Tidak ada file gambar yang dipilih.")

    safe_name = secure_filename(file_storage.filename)
    if not safe_name:
        raise ImageValidationError("Nama file tidak valid.")

    ext = get_extension(file_storage.filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Format file '.{ext or 'unknown'}' tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP."
        )

    raw_bytes = file_storage.read(MAX_FILE_SIZE_BYTES + 1)
    if not raw_bytes:
        raise ImageValidationError("File gambar kosong atau tidak dapat dibaca.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError("Ukuran file melebihi batas maksimum 10 MB.")

    # Verifikasi header & integritas gambar dengan Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            verify_img.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            "File bukan gambar yang valid atau file gambar rusak."
        ) from exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            orig_format = (img.format or ext).upper()
            if orig_format not in {"JPEG", "JPG", "PNG", "WEBP"}:
                raise ImageValidationError(
                    f"Isi file terdeteksi sebagai {orig_format}, bukan JPG/JPEG/PNG/WEBP."
                )

            # Koreksi orientasi EXIF agar foto dari ponsel tetap tegak
            img = ImageOps.exif_transpose(img)
            orig_width, orig_height = img.size

            # Konversi aman ke RGB 3 channel
            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                rgb_img = background
            else:
                rgb_img = img.convert("RGB")

            # Resize ke 224 x 224 menggunakan resampling berkualitas tinggi
            resized = rgb_img.resize(TARGET_SIZE, Image.Resampling.BILINEAR)
            img_array = np.asarray(resized, dtype=np.float32)

            if img_array.shape != (TARGET_SIZE[0], TARGET_SIZE[1], 3):
                raise ImageValidationError(
                    f"Dimensi citra hasil konversi tidak valid: {img_array.shape}."
                )
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(
            "Gagal memproses citra. Pastikan file tidak rusak dan coba kembali."
        ) from exc

    batch_rgb = np.expand_dims(img_array, axis=0)
    metadata = {
        "filename": safe_name,
        "format": orig_format,
        "original_width": orig_width,
        "original_height": orig_height,
        "processed_size": f"{TARGET_SIZE[0]}x{TARGET_SIZE[1]}",
        "channels": 3,
        "size_bytes": len(raw_bytes),
        "size_kb": round(len(raw_bytes) / 1024, 1),
    }
    return batch_rgb, metadata


def preprocess_for_resnet50v2(batch_rgb: np.ndarray) -> np.ndarray:
    """Preprocess RGB batch [0, 255] specifically for ResNet50V2.

    Menggunakan tf.keras.applications.resnet_v2.preprocess_input secara terpisah
    dengan salinan array agar tidak memengaruhi input model lain.
    """
    arr = np.array(batch_rgb, dtype=np.float32, copy=True)
    try:
        from tensorflow.keras.applications.resnet_v2 import (
            preprocess_input as resnet_v2_preprocess,
        )

        return resnet_v2_preprocess(arr)
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow tidak terpasang. Instal TensorFlow melalui requirements.txt."
        ) from exc


def preprocess_for_mobilenetv2(batch_rgb: np.ndarray) -> np.ndarray:
    """Preprocess RGB batch [0, 255] specifically for MobileNetV2.

    Menggunakan tf.keras.applications.mobilenet_v2.preprocess_input secara terpisah
    dengan salinan array agar tidak memengaruhi input model lain.
    """
    arr = np.array(batch_rgb, dtype=np.float32, copy=True)
    try:
        from tensorflow.keras.applications.mobilenet_v2 import (
            preprocess_input as mobilenet_v2_preprocess,
        )

        return mobilenet_v2_preprocess(arr)
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow tidak terpasang. Instal TensorFlow melalui requirements.txt."
        ) from exc


def find_sample_image_url(class_name: str, static_dir: str) -> str | None:
    """Look up an optional sample leaf image placed in static/images/samples/."""
    samples_dir = os.path.join(static_dir, "images", "samples")
    if not os.path.isdir(samples_dir):
        return None
    for ext in ("jpg", "jpeg", "png", "webp"):
        candidate = f"{class_name}.{ext}"
        if os.path.isfile(os.path.join(samples_dir, candidate)):
            return f"/static/images/samples/{candidate}"
        # Dukung juga huruf kecil
        candidate_lower = f"{class_name.lower()}.{ext}"
        if os.path.isfile(os.path.join(samples_dir, candidate_lower)):
            return f"/static/images/samples/{candidate_lower}"
    return None
