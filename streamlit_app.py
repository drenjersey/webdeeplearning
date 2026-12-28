"""Durian Checker — Streamlit Application (Streamlit Community Cloud Ready).

Implementasi penelitian UAS:
"Perbandingan Kinerja Model ResNet50V2 dan MobileNetV2 pada Klasifikasi
Varietas Durian Berdasarkan Citra Daun Menggunakan Transfer Learning"
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from utils.evaluation import (
    find_colab_images,
    load_dataset_metadata,
    load_evaluation_data,
)
from utils.prediction import CLOSED_SET_WARNING, ModelManager
from utils.preprocessing import (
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
HERO_IMAGE_PATH = os.path.join(STATIC_DIR, "images", "hero-durian-leaf.jpg")

RESEARCH_TITLE = (
    "Perbandingan Kinerja Model ResNet50V2 dan MobileNetV2 pada Klasifikasi "
    "Varietas Durian Berdasarkan Citra Daun Menggunakan Transfer Learning"
)

PUBLIC_TEST_SLOTS: List[Dict[str, Any]] = [
    {"id": 1, "default_label": "Bawor"},
    {"id": 2, "default_label": "Bawor"},
    {"id": 3, "default_label": "DuriHitam"},
    {"id": 4, "default_label": "MusangKing"},
    {"id": 5, "default_label": "MusangKing"},
    {"id": 6, "default_label": "SuperTembaga"},
]


class UploadedFileAdapter:
    """Adapt Streamlit UploadedFile to the FileStorage interface expected by utils.preprocessing."""

    def __init__(self, filename: str, raw_bytes: bytes) -> None:
        self.filename = filename
        self._buf = io.BytesIO(raw_bytes)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)


st.set_page_config(
    page_title="Durian Checker",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal black & green matte CSS overrides (tanpa logo / tanpa efek glow)
st.markdown(
    """
    <style>
      .stApp {
        background-color: #0f1210;
        color: #eef2ef;
      }
      section[data-testid="stSidebar"] {
        background-color: #0c0f0d;
        border-right: 1px solid #252d28;
      }
      div[data-testid="stMetric"] {
        background-color: #151916;
        border: 1px solid #252d28;
        border-radius: 8px;
        padding: 14px 16px;
      }
      .dc-brand {
        font-size: 20px;
        font-weight: 700;
        color: #72cf96;
        letter-spacing: -0.015em;
        margin-bottom: 4px;
      }
      .dc-sub {
        font-size: 12.5px;
        color: #7d8a82;
        margin-bottom: 14px;
      }
      .dc-box {
        background: #151916;
        border: 1px solid #252d28;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 12px;
      }
      .dc-research {
        border-left: 3px solid #22a055;
        background: #0c0f0d;
        padding: 10px 14px;
        font-size: 13px;
        color: #b4bfb8;
        margin: 10px 0 6px;
      }
      .dc-pred-card-resnet {
        background: #151916;
        border: 1px solid #252d28;
        border-top: 3px solid #22a055;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 10px;
      }
      .dc-pred-card-mobilenet {
        background: #151916;
        border: 1px solid #252d28;
        border-top: 3px solid #8aa89b;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 10px;
      }
      .dc-label-cap {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #7d8a82;
      }
      .dc-pred-val {
        font-size: 26px;
        font-weight: 700;
        color: #eef2ef;
        margin-top: 2px;
      }
      .dc-conf-green {
        font-size: 22px;
        font-weight: 700;
        color: #72cf96;
        font-family: monospace;
      }
      .dc-conf-sage {
        font-size: 22px;
        font-weight: 700;
        color: #b7d0c5;
        font-family: monospace;
      }
      .dc-split-bar {
        display: flex;
        height: 16px;
        border-radius: 4px;
        overflow: hidden;
        border: 1px solid #252d28;
        margin: 10px 0 8px;
      }
      .dc-footer {
        margin-top: 32px;
        padding-top: 14px;
        border-top: 1px solid #252d28;
        font-size: 12px;
        color: #7d8a82;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model ResNet50V2 dan MobileNetV2...")
def get_model_manager() -> ModelManager:
    manager = ModelManager(MODELS_DIR, CLASS_INDICES_PATH)
    manager.load_all_once()
    return manager


@st.cache_data
def get_static_data(class_names: tuple[str, ...]):
    eval_data = load_evaluation_data(MODEL_METRICS_PATH, EVAL_DATA_DIR, list(class_names))
    dataset_data = load_dataset_metadata(DATASET_METADATA_PATH, STATIC_DIR)
    colab_images = find_colab_images(STATIC_DIR)
    return eval_data, dataset_data, colab_images


def plot_probability_bars(title: str, breakdown: List[Dict[str, Any]], top_label: str, top_color: str, edge_color: str):
    """Create a white Matplotlib/Colab-style horizontal probability bar chart."""
    labels = [item["label"] for item in breakdown][::-1]
    probs = [item["probability"] for item in breakdown][::-1]
    colors = [top_color if lbl == top_label else "#cbd5d1" for lbl in labels]
    edges = [edge_color if lbl == top_label else "#9ca3af" for lbl in labels]

    fig, ax = plt.subplots(figsize=(5.6, 2.7), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    bars = ax.barh(labels, probs, color=colors, edgecolor=edges, height=0.6)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probabilitas (%)", fontsize=9, color="#111827")
    ax.set_title(title, fontsize=10, fontweight="bold", color="#111827", pad=8)
    ax.tick_params(colors="#111827", labelsize=8.5)
    ax.grid(axis="x", color="#e5e7eb", linestyle="-", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for bar, val in zip(bars, probs):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8, color="#111827")
    fig.tight_layout()
    return fig


def plot_public_test_bars(r_correct: int, r_wrong: int, m_correct: int, m_wrong: int):
    """Create a white Matplotlib/Colab-style bar chart for the 6-image external test."""
    fig, ax = plt.subplots(figsize=(5.6, 3.0), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    models = ["ResNet50V2", "MobileNetV2"]
    x = [0, 1]
    width = 0.34

    ax.bar([i - width / 2 for i in x], [r_correct, m_correct], width, label="Benar", color="#1e8e4c", edgecolor="#14532d")
    ax.bar([i + width / 2 for i in x], [r_wrong, m_wrong], width, label="Salah", color="#c94c45", edgecolor="#7f1d1d")

    ax.set_xticks(x)
    ax.set_xticklabels(models, color="#111827", fontsize=9.5)
    ax.set_ylabel("Jumlah Gambar", color="#111827", fontsize=9)
    ax.set_ylim(0, max(6, r_correct, r_wrong, m_correct, m_wrong) + 0.5)
    ax.set_title("Hasil Uji 6 Gambar Eksternal (Benar vs Salah)", fontsize=10, fontweight="bold", color="#111827", pad=8)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def render_colab_image(path_url: str | None, caption: str, expected_name: str):
    if path_url:
        local_path = os.path.join(BASE_DIR, path_url.lstrip("/").replace("/", os.sep))
        if os.path.isfile(local_path):
            st.image(local_path, caption=caption, use_container_width=True)
            return
    st.info(f"Gambar `{expected_name}` belum tersedia di folder `static/images/colab/`.")


def main() -> None:
    model_manager = get_model_manager()
    status = model_manager.get_status()
    eval_data, dataset_data, colab_images = get_static_data(tuple(status["class_names"]))

    # Sidebar — Text-only brand (tanpa logo daun)
    with st.sidebar:
        st.markdown('<div class="dc-brand">Durian Checker</div>', unsafe_allow_html=True)
        st.markdown('<div class="dc-sub">Klasifikasi Varietas Daun Durian</div>', unsafe_allow_html=True)

        page = st.radio(
            "Menu",
            ["Beranda", "Klasifikasi", "Uji 6 Gambar", "Sampling & Hasil Colab"],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption(f"Status Model: **{status['loaded_count']}/{status['total_count']}**")
        for mname, minfo in status["models"].items():
            icon = "●" if minfo["loaded"] else "○"
            label = "Siap" if minfo["loaded"] else "Belum termuat"
            st.caption(f"{icon} {mname}: {label}")
        if status["class_verified"]:
            st.caption("Label kelas: Terverifikasi")
        else:
            st.caption("Label kelas: Perlu verifikasi")

    if not status["ready"]:
        st.warning(
            f"Model belum lengkap ({status['loaded_count']}/2). Pastikan file "
            "`models/ResNet50V2_Durian.keras` dan `models/MobileNetV2_Durian.keras` tersedia."
        )
        if not status["tensorflow_available"] and status["tensorflow_error"]:
            st.caption(status["tensorflow_error"])

    # ------------------------------------------------------------------
    # PAGE 1: BERANDA
    # ------------------------------------------------------------------
    if page == "Beranda":
        col_left, col_right = st.columns([1.3, 0.7], gap="large")
        with col_left:
            st.title("Durian Checker")
            st.write(
                "Unggah foto daun durian untuk mengecek varietasnya menggunakan dua model "
                "Transfer Learning (**ResNet50V2** dan **MobileNetV2**) sekaligus melihat hasil "
                "pengujian dan sampling data dari Google Colab."
            )
            st.markdown(
                f'<div class="dc-research"><strong>Judul Penelitian:</strong> {RESEARCH_TITLE}.</div>',
                unsafe_allow_html=True,
            )
            st.write("Gunakan menu di sebelah kiri untuk membuka **Klasifikasi**, **Uji 6 Gambar**, atau **Sampling & Hasil Colab**.")
        with col_right:
            if os.path.isfile(HERO_IMAGE_PATH):
                st.image(HERO_IMAGE_PATH, caption="Citra daun durian", use_container_width=True)

        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Kelas Varietas", f"{len(status['class_names'])}", ", ".join(status["class_names"]))
        k2.metric("Status Model", f"{status['loaded_count']}/{status['total_count']} Siap", "ResNet50V2 & MobileNetV2")
        r_acc = eval_data["models"]["ResNet50V2"]["accuracy"]
        m_acc = eval_data["models"]["MobileNetV2"]["accuracy"]
        k3.metric("Akurasi ResNet50V2", f"{r_acc:.2f}%" if r_acc is not None else "Belum diimpor", "Hasil uji Colab")
        k4.metric("Akurasi MobileNetV2", f"{m_acc:.2f}%" if m_acc is not None else "Belum diimpor", "Hasil uji Colab")

        st.subheader("Status File Model")
        rows = []
        for name, info in status["models"].items():
            rows.append(
                {
                    "Model": name,
                    "File": f"models/{info['filename']}",
                    "Ukuran (MB)": info["size_mb"] if info["size_mb"] is not None else "-",
                    "Input": "224 × 224 RGB",
                    "Status": "Siap" if info["loaded"] else "Belum termuat",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 2: KLASIFIKASI
    # ------------------------------------------------------------------
    elif page == "Klasifikasi":
        st.title("Klasifikasi Daun Durian")
        st.write(
            "Unggah satu foto daun durian (JPG, JPEG, PNG, atau WEBP, maks. 10 MB). "
            "Gambar diproses langsung oleh **ResNet50V2** dan **MobileNetV2**."
        )

        col_up, col_prev = st.columns([1.05, 0.95], gap="large")
        with col_up:
            uploaded = st.file_uploader(
                "Pilih gambar daun durian",
                type=["jpg", "jpeg", "png", "webp"],
                help="Maksimal 10 MB. Gambar diproses di memori dan tidak disimpan permanen.",
            )
            analyze_clicked = st.button(
                "ANALYZE IMAGE",
                type="primary",
                disabled=(uploaded is None),
                use_container_width=True,
            )

        with col_prev:
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                try:
                    preview_img = Image.open(io.BytesIO(raw_bytes))
                    st.image(preview_img, caption=f"{uploaded.name} ({preview_img.width}×{preview_img.height} px • {len(raw_bytes)/1024:.1f} KB)", use_container_width=True)
                except Exception:
                    st.error("File tidak dapat ditampilkan sebagai gambar yang valid.")
            else:
                st.info("Belum ada gambar yang dipilih.")

        if analyze_clicked and uploaded is not None:
            raw_bytes = uploaded.getvalue()
            adapter = UploadedFileAdapter(uploaded.name, raw_bytes)
            try:
                batch_rgb, img_meta = validate_and_load_image(adapter)
            except ImageValidationError as exc:
                st.error(str(exc))
                st.stop()

            if not status["ready"]:
                st.error(
                    "Model Deep Learning belum siap digunakan untuk prediksi langsung. "
                    "Pastikan kedua file `.keras` tersedia di folder `models/`."
                )
                st.stop()

            with st.spinner("Menjalankan inferensi ResNet50V2 dan MobileNetV2..."):
                result = model_manager.predict_both(batch_rgb)

            resnet = result["predictions"]["ResNet50V2"]
            mobilenet = result["predictions"]["MobileNetV2"]
            cmp = result["comparison"]

            st.divider()
            st.subheader("Hasil Prediksi")
            st.caption(f"File: `{img_meta['filename']}` • Diproses: `{img_meta['processed_size']} RGB` • {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown(
                    f"""
                    <div class="dc-pred-card-resnet">
                      <div class="dc-label-cap">ResNet50V2 • {resnet['inference_time_ms']} ms</div>
                      <div class="dc-pred-val">{resnet['predicted_class']}</div>
                      <div class="dc-conf-green">{resnet['confidence']:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                fig_r = plot_probability_bars(
                    "Probabilitas Kelas — ResNet50V2",
                    resnet["probability_breakdown"],
                    resnet["predicted_class"],
                    "#1f8f4e",
                    "#14532d",
                )
                st.pyplot(fig_r, use_container_width=True)
                plt.close(fig_r)

            with c2:
                st.markdown(
                    f"""
                    <div class="dc-pred-card-mobilenet">
                      <div class="dc-label-cap">MobileNetV2 • {mobilenet['inference_time_ms']} ms</div>
                      <div class="dc-pred-val">{mobilenet['predicted_class']}</div>
                      <div class="dc-conf-sage">{mobilenet['confidence']:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                fig_m = plot_probability_bars(
                    "Probabilitas Kelas — MobileNetV2",
                    mobilenet["probability_breakdown"],
                    mobilenet["predicted_class"],
                    "#5d8273",
                    "#3c544a",
                )
                st.pyplot(fig_m, use_container_width=True)
                plt.close(fig_m)

            st.subheader("Perbandingan Prediksi Kedua Model")
            if not cmp["agreement"]:
                st.warning(cmp["warning"])
            else:
                st.success(cmp["agreement_text"])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ResNet50V2", cmp["resnet_prediction"], f"{cmp['resnet_confidence']:.2f}%")
            m2.metric("MobileNetV2", cmp["mobilenet_prediction"], f"{cmp['mobilenet_confidence']:.2f}%")
            m3.metric("Confidence Tertinggi", cmp["higher_confidence_model"])
            m4.metric("Selisih Confidence", f"{cmp['confidence_difference']:.2f} pp")

            st.write(cmp["conclusion"])
            st.caption(cmp["confidence_note"])

        st.info(CLOSED_SET_WARNING)

    # ------------------------------------------------------------------
    # PAGE 3: UJI 6 GAMBAR EKSTERNAL
    # ------------------------------------------------------------------
    elif page == "Uji 6 Gambar":
        st.title("Uji Publik — 6 Gambar Eksternal")
        st.write(
            "Slot pengujian untuk 6 foto daun durian baru dari luar dataset: "
            "**Bawor (2)**, **DuriHitam (1)**, **MusangKing (2)**, dan **SuperTembaga (1)**."
        )
        st.warning(
            "Persentase keberhasilan pada halaman ini adalah **hasil uji coba eksternal terbatas (6 gambar)**, "
            "bukan akurasi testing resmi penelitian dataset."
        )

        if "pt_results" not in st.session_state:
            st.session_state["pt_results"] = {}

        class_names = status["class_names"]

        # Upload batch opsional
        batch_files = st.file_uploader(
            "Upload hingga 6 gambar sekaligus (opsional)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="pt_batch",
        )

        slot_files: Dict[int, Any] = {}
        slot_labels: Dict[int, str] = {}

        cols = st.columns(3, gap="medium")
        for idx, slot in enumerate(PUBLIC_TEST_SLOTS):
            sid = slot["id"]
            with cols[idx % 3]:
                with st.container(border=True):
                    st.markdown(f"**SLOT #{sid}** — Target: `{slot['default_label']}`")
                    single = st.file_uploader(
                        f"Gambar Slot #{sid}",
                        type=["jpg", "jpeg", "png", "webp"],
                        key=f"pt_file_{sid}",
                        label_visibility="collapsed",
                    )
                    chosen = single
                    if chosen is None and batch_files and idx < len(batch_files):
                        chosen = batch_files[idx]
                    slot_files[sid] = chosen

                    default_idx = class_names.index(slot["default_label"]) if slot["default_label"] in class_names else 0
                    slot_labels[sid] = st.selectbox(
                        f"Label asli Slot #{sid}",
                        options=class_names,
                        index=default_idx,
                        key=f"pt_label_{sid}",
                    )

                    if chosen is not None:
                        st.image(Image.open(io.BytesIO(chosen.getvalue())), use_container_width=True)

                    res = st.session_state["pt_results"].get(sid)
                    if res:
                        r = res["predictions"]["ResNet50V2"]
                        m = res["predictions"]["MobileNetV2"]
                        r_ok = r["predicted_class"] == slot_labels[sid]
                        m_ok = m["predicted_class"] == slot_labels[sid]
                        st.caption(
                            f"ResNet50V2: **{r['predicted_class']}** ({r['confidence']:.1f}%) — {'Benar' if r_ok else 'Salah'}\n\n"
                            f"MobileNetV2: **{m['predicted_class']}** ({m['confidence']:.1f}%) — {'Benar' if m_ok else 'Salah'}"
                        )

        b_col1, b_col2 = st.columns([1, 4])
        with b_col1:
            run_all = st.button("Uji Semua Slot", type="primary", use_container_width=True)
        with b_col2:
            if st.button("Reset Hasil"):
                st.session_state["pt_results"] = {}
                st.rerun()

        if run_all:
            if not status["ready"]:
                st.error("Kedua model .keras harus termuat sebelum menjalankan pengujian.")
            else:
                any_file = False
                with st.spinner("Menguji gambar pada slot..."):
                    for slot in PUBLIC_TEST_SLOTS:
                        sid = slot["id"]
                        fobj = slot_files[sid]
                        if fobj is None:
                            continue
                        any_file = True
                        try:
                            batch_rgb, img_meta = validate_and_load_image(
                                UploadedFileAdapter(fobj.name, fobj.getvalue())
                            )
                            pred_res = model_manager.predict_both(batch_rgb)
                            st.session_state["pt_results"][sid] = {
                                "slot": sid,
                                "filename": img_meta["filename"],
                                "true_label": slot_labels[sid],
                                "predictions": pred_res["predictions"],
                            }
                        except ImageValidationError as exc:
                            st.error(f"Slot #{sid}: {exc}")
                if not any_file:
                    st.info("Unggah minimal 1 gambar pada slot terlebih dahulu.")
                else:
                    st.rerun()

        # Rekap hasil
        tested = list(st.session_state["pt_results"].values())
        if tested:
            st.divider()
            st.subheader("Ringkasan Pengujian (Uji Coba Eksternal Terbatas)")
            r_ok_cnt = 0
            m_ok_cnt = 0
            rows = []
            for item in sorted(tested, key=lambda x: x["slot"]):
                true_lbl = slot_labels.get(item["slot"], item["true_label"])
                r = item["predictions"]["ResNet50V2"]
                m = item["predictions"]["MobileNetV2"]
                r_ok = r["predicted_class"] == true_lbl
                m_ok = m["predicted_class"] == true_lbl
                if r_ok:
                    r_ok_cnt += 1
                if m_ok:
                    m_ok_cnt += 1
                rows.append(
                    {
                        "Slot": f"#{item['slot']}",
                        "Label Sebenarnya": true_lbl,
                        "ResNet50V2": f"{r['predicted_class']} ({r['confidence']:.2f}%)",
                        "Status ResNet50V2": "Benar" if r_ok else "Salah",
                        "MobileNetV2": f"{m['predicted_class']} ({m['confidence']:.2f}%)",
                        "Status MobileNetV2": "Benar" if m_ok else "Salah",
                    }
                )
            n = len(tested)
            r_wrong = n - r_ok_cnt
            m_wrong = n - m_ok_cnt

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("ResNet50V2 Benar / Salah", f"{r_ok_cnt} / {r_wrong}", f"Dari {n} gambar")
            s2.metric("Keberhasilan ResNet50V2", f"{(r_ok_cnt / n) * 100:.1f}%", "Uji terbatas")
            s3.metric("MobileNetV2 Benar / Salah", f"{m_ok_cnt} / {m_wrong}", f"Dari {n} gambar")
            s4.metric("Keberhasilan MobileNetV2", f"{(m_ok_cnt / n) * 100:.1f}%", "Uji terbatas")

            ch_col, tb_col = st.columns(2, gap="large")
            with ch_col:
                fig_pt = plot_public_test_bars(r_ok_cnt, r_wrong, m_ok_cnt, m_wrong)
                st.pyplot(fig_pt, use_container_width=True)
                plt.close(fig_pt)
            with tb_col:
                df_pt = pd.DataFrame(rows)
                st.dataframe(df_pt, hide_index=True, use_container_width=True)
                csv_bytes = df_pt.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export Laporan CSV",
                    data=csv_bytes,
                    file_name="laporan_public_testing_6_gambar.csv",
                    mime="text/csv",
                )

    # ------------------------------------------------------------------
    # PAGE 4: SAMPLING & HASIL COLAB
    # ------------------------------------------------------------------
    elif page == "Sampling & Hasil Colab":
        st.title("Sampling Data & Hasil Uji Google Colab")
        st.write(
            "Dokumentasi hasil dari notebook `UAS_Perbandingan_ResNet50V2_MobileNetV2_Durian_(1).ipynb`: "
            "total & pembagian dataset, sampling citra, kurva accuracy/loss, confusion matrix, dan ringkasan metrik."
        )

        # 1. Dataset & Split
        st.subheader("1. Total Jumlah & Pembagian Dataset")
        totals = dataset_data["totals"]
        ratio = dataset_data["split_ratio"]

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Dataset", f"{totals['grand_total']}" if totals["grand_total"] is not None else "Belum diisi", "4 kelas varietas")
        d2.metric(f"Training ({ratio['training']}%)", f"{totals['train']}" if totals["train"] is not None else "Belum diisi", "Data latih")
        d3.metric(f"Validation ({ratio['validation']}%)", f"{totals['validation']}" if totals["validation"] is not None else "Belum diisi", "Pantau overfitting")
        d4.metric(f"Testing ({ratio['testing']}%)", f"{totals['test']}" if totals["test"] is not None else "Belum diisi", "Evaluasi akhir")

        st.markdown(
            f"""
            <div class="dc-split-bar">
              <div style="width:{ratio['training']}%;background:#1e8e4c;"></div>
              <div style="width:{ratio['validation']}%;background:#497e67;"></div>
              <div style="width:{ratio['testing']}%;background:#8aa89b;"></div>
            </div>
            <div style="font-size:12.5px;color:#b4bfb8;margin-bottom:12px;">
              Training ({ratio['training']}%) &nbsp;•&nbsp; Validation ({ratio['validation']}%) &nbsp;•&nbsp; Testing ({ratio['testing']}%)
            </div>
            """,
            unsafe_allow_html=True,
        )

        ds_rows = []
        for idx, v in enumerate(dataset_data["varieties"]):
            ds_rows.append(
                {
                    "Indeks": status["class_indices"].get(v["name"], idx),
                    "Kelas Varietas": v["name"],
                    "Training": v["train"] if v["train"] is not None else "-",
                    "Validation": v["validation"] if v["validation"] is not None else "-",
                    "Testing": v["test"] if v["test"] is not None else "-",
                    "Total": v["total"] if v["total"] is not None else "-",
                }
            )
        ds_rows.append(
            {
                "Indeks": "-",
                "Kelas Varietas": "Total Keseluruhan",
                "Training": totals["train"] if totals["train"] is not None else "-",
                "Validation": totals["validation"] if totals["validation"] is not None else "-",
                "Testing": totals["test"] if totals["test"] is not None else "-",
                "Total": totals["grand_total"] if totals["grand_total"] is not None else "-",
            }
        )
        st.dataframe(pd.DataFrame(ds_rows), hide_index=True, use_container_width=True)

        # 2. Sampling gambar dari Colab
        st.subheader("2. Sampling Data Citra Daun")
        render_colab_image(
            colab_images.get("dataset_samples"),
            "12 sampel citra daun durian dari output Google Colab (Cell 12)",
            "dataset_samples.png",
        )

        # 3. Kurva Accuracy & Loss
        st.subheader("3. Kurva Training & Validation (Accuracy & Loss)")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            render_colab_image(
                colab_images.get("resnet50v2_curve"),
                "ResNet50V2 — Accuracy & Loss Curve (Cell 20)",
                "resnet50v2_curve.png",
            )
        with c2:
            render_colab_image(
                colab_images.get("mobilenetv2_curve"),
                "MobileNetV2 — Accuracy & Loss Curve (Cell 22)",
                "mobilenetv2_curve.png",
            )

        # 4. Confusion Matrix
        st.subheader("4. Confusion Matrix")
        cm1, cm2 = st.columns(2, gap="large")
        with cm1:
            render_colab_image(
                colab_images.get("resnet50v2_cm"),
                "Confusion Matrix — ResNet50V2 (Cell 20)",
                "resnet50v2_cm.png",
            )
        with cm2:
            render_colab_image(
                colab_images.get("mobilenetv2_cm"),
                "Confusion Matrix — MobileNetV2 (Cell 22)",
                "mobilenetv2_cm.png",
            )

        # 5. Ringkasan Metrik & Grafik Perbandingan
        st.subheader("5. Ringkasan Metrik Evaluasi Testing")
        t_col, g_col = st.columns(2, gap="large")
        with t_col:
            r = eval_data["models"]["ResNet50V2"]
            m = eval_data["models"]["MobileNetV2"]
            metric_rows = [
                {"Metrik": "Accuracy", "ResNet50V2": f"{r['accuracy']:.2f}%" if r["accuracy"] is not None else "-", "MobileNetV2": f"{m['accuracy']:.2f}%" if m["accuracy"] is not None else "-"},
                {"Metrik": "Precision (weighted)", "ResNet50V2": f"{r['precision']:.2f}%" if r["precision"] is not None else "-", "MobileNetV2": f"{m['precision']:.2f}%" if m["precision"] is not None else "-"},
                {"Metrik": "Recall (weighted)", "ResNet50V2": f"{r['recall']:.2f}%" if r["recall"] is not None else "-", "MobileNetV2": f"{m['recall']:.2f}%" if m["recall"] is not None else "-"},
                {"Metrik": "F1-Score (weighted)", "ResNet50V2": f"{r['f1_score']:.2f}%" if r["f1_score"] is not None else "-", "MobileNetV2": f"{m['f1_score']:.2f}%" if m["f1_score"] is not None else "-"},
                {"Metrik": "Training Time", "ResNet50V2": r["training_time_display"] or "-", "MobileNetV2": m["training_time_display"] or "-"},
            ]
            st.dataframe(pd.DataFrame(metric_rows), hide_index=True, use_container_width=True)
            st.caption("Parameter: Transfer Learning (ImageNet), 224×224 RGB, Adam, LR 0.00005, 15 epoch, split 70% Train / 15% Val / 15% Test.")
        with g_col:
            render_colab_image(
                colab_images.get("comparison_chart"),
                "Perbandingan Metrik Evaluasi (Cell 24)",
                "comparison_chart.png",
            )

    # Footer
    st.markdown(
        f'<div class="dc-footer"><strong>Catatan:</strong> {CLOSED_SET_WARNING} &nbsp;|&nbsp; © {datetime.now().year} Durian Checker</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
