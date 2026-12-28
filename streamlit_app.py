"""Durian Checker — Streamlit Application (Matched to Local Flask UI).

Implementasi penelitian UAS:
"Perbandingan Kinerja Model ResNet50V2 dan MobileNetV2 pada Klasifikasi
Varietas Durian Berdasarkan Citra Daun Menggunakan Transfer Learning"
"""

from __future__ import annotations

import base64
import html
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

NAV_ITEMS = [
    ("home", "Beranda"),
    ("classification", "Klasifikasi"),
    ("public_testing", "Uji 4 Gambar"),
    ("hasil_uji", "Sampling & Hasil Colab"),
]

PUBLIC_TEST_SLOTS: List[Dict[str, Any]] = [
    {"id": 1, "default_label": "Bawor"},
    {"id": 2, "default_label": "DuriHitam"},
    {"id": 3, "default_label": "MusangKing"},
    {"id": 4, "default_label": "SuperTembaga"},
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
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS — Matched to Local Flask Matte Black & Green UI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap" rel="stylesheet" />
    <style>
      :root {
        --dc-bg: #0f1210;
        --dc-surface: #151916;
        --dc-surface-alt: #1a201c;
        --dc-well: #0c0f0d;
        --dc-border: #252d28;
        --dc-border-strong: #344038;
        --dc-green: #22a055;
        --dc-green-light: #72cf96;
        --dc-green-tint: rgba(34, 160, 85, 0.12);
        --dc-green-border: rgba(34, 160, 85, 0.42);
        --dc-sage: #8aa89b;
        --dc-sage-tint: rgba(138, 168, 155, 0.12);
        --dc-sage-border: rgba(138, 168, 155, 0.35);
        --dc-amber: #d49a3a;
        --dc-amber-tint: rgba(212, 154, 58, 0.10);
        --dc-amber-border: rgba(212, 154, 58, 0.35);
        --dc-red: #d05850;
        --dc-red-tint: rgba(208, 88, 80, 0.10);
        --dc-red-border: rgba(208, 88, 80, 0.35);
        --dc-text: #eef2ef;
        --dc-text-2: #b4bfb8;
        --dc-text-3: #7d8a82;
        --dc-font: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
        --dc-mono: "JetBrains Mono", Consolas, "Courier New", monospace;
      }

      /* Hide Streamlit default chrome & sidebar */
      section[data-testid="stSidebar"],
      [data-testid="collapsedControl"],
      #MainMenu,
      footer,
      header[data-testid="stHeader"] {
        display: none !important;
      }

      .stApp,
      [data-testid="stAppViewContainer"] {
        background-color: var(--dc-bg) !important;
        color: var(--dc-text) !important;
        font-family: var(--dc-font) !important;
      }

      .block-container {
        max-width: 1140px !important;
        padding-top: 0 !important;
        padding-bottom: 2.5rem !important;
        padding-left: 20px !important;
        padding-right: 20px !important;
      }

      /* Top navbar wrapper */
      div[data-testid="stVerticalBlockBorderWrapper"].dc-nav-wrap,
      .dc-topbar-bar {
        background: #0c0f0d;
        border-bottom: 1px solid var(--dc-border);
        margin: 0 -20px 24px -20px;
        padding: 10px 20px;
      }

      .dc-brand {
        font-size: 16px;
        font-weight: 700;
        color: var(--dc-green-light);
        letter-spacing: -0.015em;
        line-height: 36px;
        white-space: nowrap;
      }

      .dc-status-chip {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 12px;
        font-weight: 500;
        padding: 6px 11px;
        border-radius: 6px;
        border: 1px solid var(--dc-border);
        background: var(--dc-surface);
        color: var(--dc-text-2);
        white-space: nowrap;
        float: right;
        margin-top: 2px;
      }
      .dc-status-chip.ok {
        color: var(--dc-green-light);
        border-color: var(--dc-green-border);
        background: var(--dc-green-tint);
      }
      .dc-status-chip.warn {
        color: #e6b96d;
        border-color: var(--dc-amber-border);
        background: var(--dc-amber-tint);
      }
      .dc-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
      }
      .dc-dot.ok { background: #2fb865; }
      .dc-dot.warn { background: var(--dc-amber); }

      /* Style navbar Streamlit buttons to match Flask top nav */
      div[data-testid="stHorizontalBlock"]:first-of-type {
        background: #0c0f0d;
        border-bottom: 1px solid var(--dc-border);
        padding: 12px 18px;
        margin: 0 -18px 26px -18px;
        align-items: center;
      }

      div[data-testid="stHorizontalBlock"]:first-of-type button {
        border-radius: 6px !important;
        font-size: 13.5px !important;
        font-weight: 500 !important;
        padding: 6px 12px !important;
        min-height: 36px !important;
        transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease !important;
        white-space: nowrap !important;
      }

      div[data-testid="stHorizontalBlock"]:first-of-type button[kind="secondary"] {
        background: transparent !important;
        color: var(--dc-text-2) !important;
        border: 1px solid transparent !important;
      }
      div[data-testid="stHorizontalBlock"]:first-of-type button[kind="secondary"]:hover {
        color: var(--dc-text) !important;
        background: var(--dc-surface) !important;
        border-color: var(--dc-border) !important;
      }
      div[data-testid="stHorizontalBlock"]:first-of-type button[kind="primary"] {
        background: var(--dc-green-tint) !important;
        color: var(--dc-green-light) !important;
        border: 1px solid var(--dc-green-border) !important;
        font-weight: 600 !important;
      }

      /* General buttons */
      button[kind="primary"] {
        background-color: var(--dc-green) !important;
        color: #08120c !important;
        border: 1px solid var(--dc-green) !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        transition: background 0.15s ease !important;
      }
      button[kind="primary"]:hover:not(:disabled) {
        background-color: #27b360 !important;
        border-color: #27b360 !important;
      }
      button[kind="secondary"] {
        background-color: var(--dc-surface-alt) !important;
        color: var(--dc-text) !important;
        border: 1px solid var(--dc-border-strong) !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
      }
      button[kind="secondary"]:hover:not(:disabled) {
        background-color: #202823 !important;
        border-color: #46574c !important;
      }

      /* Tags & badges */
      .dc-tag {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 9px;
        border-radius: 4px;
        font-size: 11.5px;
        font-weight: 600;
        border: 1px solid var(--dc-border-strong);
        background: var(--dc-surface-alt);
        color: var(--dc-text-2);
        white-space: nowrap;
      }
      .dc-tag-green {
        background: var(--dc-green-tint);
        border-color: var(--dc-green-border);
        color: var(--dc-green-light);
      }
      .dc-tag-sage {
        background: var(--dc-sage-tint);
        border-color: var(--dc-sage-border);
        color: #b7d0c5;
      }
      .dc-tag-warn {
        background: var(--dc-amber-tint);
        border-color: var(--dc-amber-border);
        color: #e6b96d;
      }
      .dc-tag-err {
        background: var(--dc-red-tint);
        border-color: var(--dc-red-border);
        color: #eb938d;
      }

      /* Page header */
      .dc-page-head {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-end;
        justify-content: space-between;
        gap: 16px;
        padding-bottom: 16px;
        margin-bottom: 22px;
        border-bottom: 1px solid var(--dc-border);
      }
      .dc-page-head h1 {
        font-size: 24px;
        font-weight: 700;
        margin: 0;
        color: var(--dc-text);
        letter-spacing: -0.015em;
      }
      .dc-page-head p {
        font-size: 14px;
        color: var(--dc-text-2);
        margin: 5px 0 0 0;
        max-width: 700px;
      }

      .dc-section-head {
        margin: 28px 0 12px 0;
      }
      .dc-section-head h2 {
        font-size: 18px;
        font-weight: 700;
        margin: 0;
        color: var(--dc-text);
      }
      .dc-section-head p {
        font-size: 13px;
        color: var(--dc-text-3);
        margin: 2px 0 0 0;
      }

      /* Notices */
      .dc-notice {
        padding: 12px 15px;
        border-radius: 6px;
        font-size: 13px;
        line-height: 1.5;
        border: 1px solid var(--dc-border);
        background: var(--dc-surface);
        color: var(--dc-text-2);
        margin: 14px 0 18px 0;
      }
      .dc-notice-warn {
        background: var(--dc-amber-tint);
        border-color: var(--dc-amber-border);
        color: #efd095;
      }
      .dc-notice-ok {
        background: var(--dc-green-tint);
        border-color: var(--dc-green-border);
        color: #b7ebd0;
      }
      .dc-notice-err {
        background: var(--dc-red-tint);
        border-color: var(--dc-red-border);
        color: #f0b0ab;
      }

      /* Home Hero Card (exact match to Flask .home-hero) */
      .dc-hero {
        display: grid;
        grid-template-columns: 1.25fr 0.75fr;
        background: var(--dc-surface);
        border: 1px solid var(--dc-border);
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 20px;
      }
      .dc-hero-body {
        padding: 32px;
        display: flex;
        flex-direction: column;
        justify-content: center;
      }
      .dc-hero-body h1 {
        font-size: 34px;
        font-weight: 700;
        line-height: 1.15;
        margin: 10px 0 0 0;
        color: var(--dc-text);
        letter-spacing: -0.02em;
      }
      .dc-hero-desc {
        margin-top: 10px;
        font-size: 14.5px;
        color: var(--dc-text-2);
        line-height: 1.55;
      }
      .dc-research-box {
        margin-top: 18px;
        padding: 11px 14px;
        border-left: 3px solid var(--dc-green);
        background: var(--dc-well);
        font-size: 12.5px;
        color: var(--dc-text-2);
      }
      .dc-hero-img {
        background: var(--dc-well);
        border-left: 1px solid var(--dc-border);
        min-height: 260px;
        overflow: hidden;
      }
      .dc-hero-img img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
      }

      /* Custom KPI Stat Cards (NO ↑ delta arrow!) */
      .dc-grid-4 {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 18px;
      }
      .dc-grid-3 {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 16px;
        margin-bottom: 18px;
      }
      .dc-stat-card {
        background: var(--dc-surface);
        border: 1px solid var(--dc-border);
        border-radius: 8px;
        padding: 16px 18px;
        transition: border-color 0.15s ease;
      }
      .dc-stat-card:hover {
        border-color: var(--dc-border-strong);
      }
      .dc-stat-label {
        font-size: 11.5px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--dc-text-3);
        font-weight: 600;
      }
      .dc-stat-val {
        font-size: 24px;
        font-weight: 700;
        margin-top: 6px;
        color: var(--dc-text);
        font-family: var(--dc-mono);
        line-height: 1.2;
      }
      .dc-stat-val.green { color: var(--dc-green-light); }
      .dc-stat-val.sage { color: #b7d0c5; }
      .dc-stat-val.err { color: #eb938d; }
      .dc-stat-val.warn { color: var(--dc-amber); font-size: 16px; font-family: var(--dc-font); }
      .dc-stat-sub {
        font-size: 12px;
        color: var(--dc-text-3);
        margin-top: 4px;
      }

      /* Menu cards */
      .dc-menu-card {
        background: var(--dc-surface);
        border: 1px solid var(--dc-border);
        border-radius: 8px;
        padding: 20px;
        transition: border-color 0.15s ease, transform 0.15s ease;
        height: 100%;
      }
      .dc-menu-card:hover {
        border-color: var(--dc-green-border);
        transform: translateY(-2px);
      }
      .dc-menu-card h3 {
        font-size: 15.5px;
        font-weight: 700;
        margin: 10px 0 4px 0;
        color: var(--dc-text);
      }
      .dc-menu-card p {
        font-size: 12.5px;
        color: var(--dc-text-3);
        margin: 0;
        line-height: 1.5;
      }

      /* Clean HTML Table */
      .dc-card {
        background: var(--dc-surface);
        border: 1px solid var(--dc-border);
        border-radius: 8px;
        padding: 18px 20px;
        margin-bottom: 16px;
      }
      .dc-table-wrap {
        width: 100%;
        overflow-x: auto;
      }
      .dc-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 13.5px;
      }
      .dc-table th,
      .dc-table td {
        padding: 10px 12px;
        text-align: left;
        border-bottom: 1px solid var(--dc-border);
      }
      .dc-table th {
        font-size: 11.5px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--dc-text-3);
        background: var(--dc-well);
        font-weight: 600;
      }
      .dc-table tr:last-child td { border-bottom: none; }
      .dc-table tr.total-row td {
        font-weight: 700;
        background: #101612;
        color: var(--dc-text);
      }
      .mono { font-family: var(--dc-mono); }

      /* Scanning animation overlay */
      .dc-preview-stage {
        position: relative;
        background: var(--dc-well);
        border: 1px solid var(--dc-border);
        border-radius: 6px;
        min-height: 250px;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
      }
      .dc-preview-stage img {
        max-height: 290px;
        width: 100%;
        object-fit: contain;
        display: block;
      }
      .dc-scan-overlay {
        position: absolute;
        inset: 0;
        background: rgba(12, 15, 13, 0.84);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 10px;
        color: var(--dc-text);
        font-size: 13.5px;
        font-weight: 500;
      }
      .dc-spinner {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        border: 3px solid var(--dc-border-strong);
        border-top-color: var(--dc-green);
        animation: dcSpin 0.8s linear infinite;
      }
      .dc-scan-line {
        position: absolute;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--dc-green-light), transparent);
        animation: dcScan 1.5s ease-in-out infinite;
      }
      @keyframes dcSpin { to { transform: rotate(360deg); } }
      @keyframes dcScan {
        0% { top: 6%; opacity: 0.35; }
        50% { top: 92%; opacity: 1; }
        100% { top: 6%; opacity: 0.35; }
      }

      /* Prediction Result Cards */
      .dc-result-card {
        background: var(--dc-surface);
        border: 1px solid var(--dc-border);
        border-radius: 8px;
        padding: 18px 20px;
        margin-bottom: 12px;
        animation: dcFadeUp 0.35s ease;
      }
      .dc-result-card.resnet { border-top: 3px solid var(--dc-green); }
      .dc-result-card.mobilenet { border-top: 3px solid var(--dc-sage); }
      @keyframes dcFadeUp {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
      }
      .dc-result-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
      }
      .dc-pred-summary {
        background: var(--dc-well);
        border: 1px solid var(--dc-border);
        border-radius: 6px;
        padding: 15px 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        margin-bottom: 16px;
      }
      .dc-pred-caption {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--dc-text-3);
      }
      .dc-pred-name {
        font-size: 24px;
        font-weight: 700;
        color: var(--dc-text);
        margin-top: 2px;
      }
      .dc-pred-conf {
        font-family: var(--dc-mono);
        font-size: 26px;
        font-weight: 700;
      }
      .dc-result-card.resnet .dc-pred-conf { color: var(--dc-green-light); }
      .dc-result-card.mobilenet .dc-pred-conf { color: #b7d0c5; }

      /* Probability breakdown bars */
      .dc-prob-row { margin-bottom: 9px; }
      .dc-prob-head {
        display: flex;
        justify-content: space-between;
        font-size: 12.5px;
        margin-bottom: 4px;
      }
      .dc-prob-track {
        height: 8px;
        background: var(--dc-well);
        border: 1px solid var(--dc-border);
        border-radius: 3px;
        overflow: hidden;
      }
      .dc-prob-fill {
        height: 100%;
        border-radius: 2px;
        animation: dcGrowBar 0.55s cubic-bezier(0.22, 1, 0.36, 1) forwards;
      }
      .dc-prob-fill.emerald { background: var(--dc-green); }
      .dc-prob-fill.sage { background: var(--dc-sage); }
      .dc-prob-fill.muted { background: #36413b; }
      @keyframes dcGrowBar {
        from { width: 0%; }
      }

      /* Comparison 4 tiles */
      .dc-cmp-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin: 14px 0;
      }
      .dc-cmp-tile {
        background: var(--dc-well);
        border: 1px solid var(--dc-border);
        border-radius: 6px;
        padding: 12px 14px;
      }
      .dc-cmp-tile .lbl {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--dc-text-3);
      }
      .dc-cmp-tile .val {
        font-size: 15px;
        font-weight: 700;
        margin-top: 4px;
        color: var(--dc-text);
      }

      /* White Colab / Matplotlib frame */
      .dc-colab-frame {
        background: #ffffff;
        color: #1f2937;
        border: 1px solid #cbd5d1;
        border-radius: 4px;
        padding: 14px 16px 12px;
        margin-bottom: 6px;
      }
      .dc-colab-title {
        font-family: "DejaVu Sans", var(--dc-font);
        font-size: 13px;
        font-weight: 700;
        color: #111827;
        text-align: center;
        margin-bottom: 8px;
      }
      .dc-colab-frame img {
        width: 100%;
        height: auto;
        display: block;
        border-radius: 2px;
      }
      .dc-colab-caption {
        font-size: 12px;
        color: var(--dc-text-3);
        margin-bottom: 14px;
      }

      /* Split bar */
      .dc-split-bar {
        display: flex;
        height: 16px;
        border-radius: 4px;
        overflow: hidden;
        border: 1px solid var(--dc-border);
        margin: 12px 0 10px;
      }
      .dc-split-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        font-size: 12.5px;
        color: var(--dc-text-2);
        margin-bottom: 14px;
      }
      .dc-swatch {
        width: 11px;
        height: 11px;
        border-radius: 2px;
        display: inline-block;
        margin-right: 6px;
        vertical-align: -1px;
      }

      /* File uploader dark styling */
      [data-testid="stFileUploaderDropzone"] {
        background-color: var(--dc-well) !important;
        border: 1.5px dashed var(--dc-green-border) !important;
        border-radius: 6px !important;
      }
      [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--dc-green) !important;
        background-color: #101913 !important;
      }

      /* Bordered slot containers */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--dc-surface) !important;
        border-color: var(--dc-border) !important;
        border-radius: 8px !important;
      }

      /* Footer */
      .dc-footer {
        margin-top: 38px;
        padding-top: 18px;
        border-top: 1px solid var(--dc-border);
        font-size: 12.5px;
        color: var(--dc-text-3);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 12px;
      }
      .dc-footer-note {
        max-width: 720px;
        color: var(--dc-text-2);
      }

      /* Responsive */
      @media (max-width: 860px) {
        .dc-hero { grid-template-columns: 1fr; }
        .dc-hero-img { border-left: none; border-top: 1px solid var(--dc-border); max-height: 260px; }
        .dc-grid-4, .dc-cmp-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .dc-grid-3 { grid-template-columns: 1fr; }
      }
      @media (max-width: 520px) {
        .dc-grid-4, .dc-cmp-grid { grid-template-columns: 1fr; }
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


def _img_to_data_uri(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    with open(path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def plot_probability_bars(
    title: str,
    breakdown: List[Dict[str, Any]],
    top_label: str,
    top_color: str,
    edge_color: str,
):
    labels = [item["label"] for item in breakdown][::-1]
    probs = [item["probability"] for item in breakdown][::-1]
    colors = [top_color if lbl == top_label else "#cbd5d1" for lbl in labels]
    edges = [edge_color if lbl == top_label else "#9ca3af" for lbl in labels]

    fig, ax = plt.subplots(figsize=(5.4, 2.5), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    bars = ax.barh(labels, probs, color=colors, edgecolor=edges, height=0.62)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probabilitas (%)", fontsize=8.5, color="#111827")
    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#111827", pad=8)
    ax.tick_params(colors="#111827", labelsize=8.5)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for bar, val in zip(bars, probs):
        ax.text(
            val + 1.4,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8,
            color="#111827",
        )
    fig.tight_layout()
    return fig


def plot_public_test_bars(r_correct: int, r_wrong: int, m_correct: int, m_wrong: int):
    fig, ax = plt.subplots(figsize=(5.4, 2.9), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    x = [0, 1]
    width = 0.34

    ax.bar(
        [i - width / 2 for i in x],
        [r_correct, m_correct],
        width,
        label="Benar",
        color="#1e8e4c",
        edgecolor="#14532d",
    )
    ax.bar(
        [i + width / 2 for i in x],
        [r_wrong, m_wrong],
        width,
        label="Salah",
        color="#c94c45",
        edgecolor="#7f1d1d",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["ResNet50V2", "MobileNetV2"], color="#111827", fontsize=9.5)
    ax.set_ylabel("Jumlah Gambar", color="#111827", fontsize=9)
    ax.set_ylim(0, max(4, r_correct, r_wrong, m_correct, m_wrong) + 0.5)
    ax.set_yticks(range(0, max(4, r_correct, r_wrong, m_correct, m_wrong) + 1))
    ax.set_title(
        "Hasil Uji 4 Gambar Eksternal (Benar vs Salah)",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        pad=8,
    )
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def _render_confidence_tag(conf: float, color_kind: str) -> str:
    if conf >= 80:
        cls = "dc-tag-green" if color_kind == "emerald" else "dc-tag-sage"
        lbl = "Keyakinan Tinggi"
    elif conf >= 55:
        cls = "dc-tag-warn"
        lbl = "Keyakinan Sedang"
    else:
        cls = "dc-tag-err"
        lbl = "Keyakinan Rendah"
    return f'<span class="dc-tag {cls}">{lbl}</span>'


def _render_prob_bars_html(breakdown: List[Dict[str, Any]], top_label: str, color_kind: str) -> str:
    rows = []
    for item in breakdown:
        is_top = item["label"] == top_label
        fill_cls = color_kind if is_top else "muted"
        weight = "700" if is_top else "500"
        t_color = "#eef2ef" if is_top else "#b4bfb8"
        pct = max(0.0, min(100.0, float(item["probability"])))
        rows.append(
            f'<div class="dc-prob-row">'
            f'<div class="dc-prob-head">'
            f'<span style="font-weight:{weight};color:{t_color};">{html.escape(item["label"])}</span>'
            f'<span class="mono" style="font-weight:{weight};color:{t_color};">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="dc-prob-track">'
            f'<div class="dc-prob-fill {fill_cls}" style="width:{pct:.2f}%;"></div>'
            f'</div></div>'
        )
    return "".join(rows)


def _render_colab_frame(path_url: str | None, title: str, expected_name: str, source_note: str):
    if path_url:
        local_path = os.path.join(BASE_DIR, path_url.lstrip("/").replace("/", os.sep))
        uri = _img_to_data_uri(local_path)
        if uri:
            st.markdown(
                f'<div class="dc-colab-frame">'
                f'<div class="dc-colab-title">{html.escape(title)}</div>'
                f'<img src="{uri}" alt="{html.escape(title)}" />'
                f'</div>'
                f'<div class="dc-colab-caption">Sumber: <span class="mono">{html.escape(source_note)}</span></div>',
                unsafe_allow_html=True,
            )
            return
    st.markdown(
        f'<div class="dc-card" style="text-align:center;color:#7d8a82;">'
        f'Gambar <span class="mono">{html.escape(expected_name)}</span> belum tersedia di '
        f'<span class="mono">static/images/colab/</span>.</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "home"

    model_manager = get_model_manager()
    status = model_manager.get_status()
    eval_data, dataset_data, colab_images = get_static_data(tuple(status["class_names"]))

    # ------------------------------------------------------------------
    # TOP HORIZONTAL NAVBAR (Matched to Flask base.html)
    # ------------------------------------------------------------------
    nav_cols = st.columns([1.8, 1.0, 1.05, 1.25, 1.85, 1.55], gap="small")
    with nav_cols[0]:
        st.markdown('<div class="dc-brand">Durian Checker</div>', unsafe_allow_html=True)

    active = st.session_state["active_page"]
    for i, (key, label) in enumerate(NAV_ITEMS):
        with nav_cols[i + 1]:
            if st.button(
                label,
                key=f"nav_{key}",
                type="primary" if active == key else "secondary",
                use_container_width=True,
            ):
                if active != key:
                    st.session_state["active_page"] = key
                    st.rerun()

    with nav_cols[5]:
        if status["ready"]:
            st.markdown(
                '<div class="dc-status-chip ok"><span class="dc-dot ok"></span>Model Siap (2/2)</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="dc-status-chip warn"><span class="dc-dot warn"></span>Model {status["loaded_count"]}/2</div>',
                unsafe_allow_html=True,
            )

    if not status["ready"]:
        err_extra = f"<br/>{html.escape(status['tensorflow_error'])}" if (not status["tensorflow_available"] and status["tensorflow_error"]) else ""
        st.markdown(
            f'<div class="dc-notice dc-notice-warn">'
            f'<strong>Model belum lengkap ({status["loaded_count"]}/2):</strong> '
            f'Pastikan <span class="mono">models/ResNet50V2_Durian.keras</span> dan '
            f'<span class="mono">models/MobileNetV2_Durian.keras</span> tersedia lalu restart aplikasi.{err_extra}'
            f'</div>',
            unsafe_allow_html=True,
        )

    page = st.session_state["active_page"]

    # ------------------------------------------------------------------
    # PAGE 1: BERANDA
    # ------------------------------------------------------------------
    if page == "home":
        hero_uri = _img_to_data_uri(HERO_IMAGE_PATH)
        hero_img_html = (
            f'<div class="dc-hero-img"><img src="{hero_uri}" alt="Foto daun durian" /></div>'
            if hero_uri
            else ""
        )
        st.markdown(
            f"""
            <div class="dc-hero">
              <div class="dc-hero-body">
                <div><span class="dc-tag dc-tag-green">4 Varietas Daun Durian</span></div>
                <h1>Durian Checker</h1>
                <div class="dc-hero-desc">
                  Unggah foto daun durian untuk mengecek varietasnya menggunakan dua model klasifikasi gambar
                  (<strong>ResNet50V2</strong> dan <strong>MobileNetV2</strong>) sekaligus melihat hasil pengujian
                  dan sampling data dari Google Colab.
                </div>
                <div class="dc-research-box">
                  <strong>Penelitian:</strong> {html.escape(RESEARCH_TITLE)}.
                </div>
              </div>
              {hero_img_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        act1, act2, _ = st.columns([1.3, 1.5, 4.2], gap="small")
        with act1:
            if st.button("Mulai Klasifikasi", type="primary", use_container_width=True, key="hero_go_cls"):
                st.session_state["active_page"] = "classification"
                st.rerun()
        with act2:
            if st.button("Sampling & Hasil Colab", type="secondary", use_container_width=True, key="hero_go_hu"):
                st.session_state["active_page"] = "hasil_uji"
                st.rerun()

        # 4 Custom KPI Cards (NO ↑ arrows!)
        r_acc = eval_data["models"]["ResNet50V2"]["accuracy"]
        m_acc = eval_data["models"]["MobileNetV2"]["accuracy"]
        r_acc_html = (
            f'<div class="dc-stat-val green">{r_acc:.2f}%</div>'
            if r_acc is not None
            else '<div class="dc-stat-val warn">Belum diimpor</div>'
        )
        m_acc_html = (
            f'<div class="dc-stat-val sage">{m_acc:.2f}%</div>'
            if m_acc is not None
            else '<div class="dc-stat-val warn">Belum diimpor</div>'
        )
        status_cls = "green" if status["ready"] else "warn"
        classes_str = html.escape(", ".join(status["class_names"]))

        st.markdown(
            f"""
            <div style="height:14px;"></div>
            <div class="dc-grid-4">
              <div class="dc-stat-card">
                <div class="dc-stat-label">Kelas Varietas</div>
                <div class="dc-stat-val">{len(status["class_names"])}</div>
                <div class="dc-stat-sub">{classes_str}</div>
              </div>
              <div class="dc-stat-card">
                <div class="dc-stat-label">Status Model</div>
                <div class="dc-stat-val {status_cls}">{status["loaded_count"]}/{status["total_count"]} Siap</div>
                <div class="dc-stat-sub">ResNet50V2 &amp; MobileNetV2</div>
              </div>
              <div class="dc-stat-card">
                <div class="dc-stat-label">Akurasi ResNet50V2</div>
                {r_acc_html}
                <div class="dc-stat-sub">Dari hasil uji Colab</div>
              </div>
              <div class="dc-stat-card">
                <div class="dc-stat-label">Akurasi MobileNetV2</div>
                {m_acc_html}
                <div class="dc-stat-sub">Dari hasil uji Colab</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Menu Utama Cards
        st.markdown(
            """
            <div class="dc-section-head">
              <h2>Menu Utama</h2>
              <p>Pilih fitur yang ingin digunakan</p>
            </div>
            <div class="dc-grid-3">
              <div class="dc-menu-card">
                <span class="dc-tag dc-tag-green">Utama</span>
                <h3>Klasifikasi Gambar</h3>
                <p>Upload satu gambar daun durian (JPG, PNG, WEBP) lalu lihat hasil prediksi ResNet50V2 dan MobileNetV2 berdampingan.</p>
              </div>
              <div class="dc-menu-card">
                <span class="dc-tag dc-tag-sage">Demo</span>
                <h3>Uji 4 Gambar Baru</h3>
                <p>Slot pengujian eksternal untuk 4 gambar daun baru (Bawor, DuriHitam, MusangKing, SuperTembaga).</p>
              </div>
              <div class="dc-menu-card">
                <span class="dc-tag">Dokumentasi</span>
                <h3>Sampling &amp; Hasil Colab</h3>
                <p>Total jumlah dataset, pembagian train/val/test, contoh gambar daun, kurva accuracy &amp; loss, dan confusion matrix dari Colab.</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Status File Model table
        table_rows = []
        for name, info in status["models"].items():
            badge = (
                f'<span class="dc-tag dc-tag-green">Siap ({info["size_mb"]} MB)</span>'
                if info["loaded"]
                else '<span class="dc-tag dc-tag-warn">Belum Termuat</span>'
            )
            table_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(name)}</strong></td>"
                f'<td class="mono" style="font-size:12.5px;">models/{html.escape(info["filename"])}</td>'
                f'<td class="mono" style="font-size:12px;">224×224 RGB</td>'
                f"<td>{badge}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <div class="dc-section-head">
              <h2>Status File Model</h2>
              <p>Model dimuat sekali saat server dijalankan</p>
            </div>
            <div class="dc-card">
              <div class="dc-table-wrap">
                <table class="dc-table">
                  <thead><tr><th>Model</th><th>Lokasi File</th><th>Input</th><th>Status</th></tr></thead>
                  <tbody>{"".join(table_rows)}</tbody>
                </table>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # PAGE 2: KLASIFIKASI (with scanning overlay + animated bars)
    # ------------------------------------------------------------------
    elif page == "classification":
        st.markdown(
            """
            <div class="dc-page-head">
              <div>
                <h1>Klasifikasi Daun Durian</h1>
                <p>Unggah foto daun durian (JPG, JPEG, PNG, atau WEBP, maks. 10 MB). Gambar diproses menggunakan <strong>ResNet50V2</strong> dan <strong>MobileNetV2</strong> secara langsung.</p>
              </div>
              <span class="dc-tag dc-tag-green">224 × 224 RGB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_up, col_prev = st.columns([1.08, 0.92], gap="medium")
        with col_up:
            with st.container(border=True):
                uploaded = st.file_uploader(
                    "Pilih gambar daun durian",
                    type=["jpg", "jpeg", "png", "webp"],
                    help="Format: JPG, JPEG, PNG, WEBP • Maks. 10 MB • Tidak disimpan permanen",
                )
                st.caption("Format: JPG, JPEG, PNG, WEBP • Maks. 10 MB • Diproses di memori (tidak disimpan)")
                btn_c1, btn_c2 = st.columns([1, 2])
                with btn_c1:
                    if st.button("Reset", disabled=("cls_result" not in st.session_state and uploaded is None), use_container_width=True):
                        st.session_state.pop("cls_result", None)
                        st.rerun()
                with btn_c2:
                    analyze_clicked = st.button(
                        "ANALYZE IMAGE",
                        type="primary",
                        disabled=(uploaded is None),
                        use_container_width=True,
                    )

        with col_prev:
            with st.container(border=True):
                preview_slot = st.empty()
                meta_slot = st.empty()
                preview_uri = None
                file_meta_txt = "File: — &nbsp;&nbsp; Ukuran: — &nbsp;&nbsp; Dimensi: —"

                if uploaded is not None:
                    raw_bytes = uploaded.getvalue()
                    try:
                        p_img = Image.open(io.BytesIO(raw_bytes))
                        ext = os.path.splitext(uploaded.name)[1].lower().lstrip(".")
                        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
                        preview_uri = f"data:image/{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
                        file_meta_txt = (
                            f'File: <strong class="mono">{html.escape(uploaded.name)}</strong> &nbsp;•&nbsp; '
                            f'Ukuran: <strong class="mono">{len(raw_bytes)/1024:.1f} KB</strong> &nbsp;•&nbsp; '
                            f'Dimensi: <strong class="mono">{p_img.width}×{p_img.height} px</strong>'
                        )
                        preview_slot.markdown(
                            f'<div class="dc-preview-stage"><img src="{preview_uri}" alt="Preview daun durian" /></div>',
                            unsafe_allow_html=True,
                        )
                    except Exception:
                        preview_slot.markdown(
                            '<div class="dc-preview-stage" style="color:#eb938d;">File bukan gambar yang valid.</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    preview_slot.markdown(
                        '<div class="dc-preview-stage" style="color:#7d8a82;">Belum ada gambar yang dipilih.</div>',
                        unsafe_allow_html=True,
                    )

                meta_slot.markdown(
                    f'<div style="font-size:12px;color:#b4bfb8;margin-top:10px;">{file_meta_txt}</div>',
                    unsafe_allow_html=True,
                )

        if analyze_clicked and uploaded is not None:
            raw_bytes = uploaded.getvalue()
            try:
                batch_rgb, img_meta = validate_and_load_image(
                    UploadedFileAdapter(uploaded.name, raw_bytes)
                )
            except ImageValidationError as exc:
                st.markdown(f'<div class="dc-notice dc-notice-err">{html.escape(str(exc))}</div>', unsafe_allow_html=True)
                st.stop()

            if not status["ready"]:
                st.markdown(
                    '<div class="dc-notice dc-notice-err">Model belum siap digunakan untuk prediksi langsung. Pastikan kedua file <span class="mono">.keras</span> ada di folder <span class="mono">models/</span>.</div>',
                    unsafe_allow_html=True,
                )
                st.stop()

            # Animated scanning effect right over the preview image!
            if preview_uri:
                preview_slot.markdown(
                    f'<div class="dc-preview-stage">'
                    f'<img src="{preview_uri}" alt="Scanning" />'
                    f'<div class="dc-scan-overlay">'
                    f'<div class="dc-scan-line"></div>'
                    f'<div class="dc-spinner"></div>'
                    f'<div>Memproses ResNet50V2 &amp; MobileNetV2...</div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            result = model_manager.predict_both(batch_rgb)
            result["image_info"] = img_meta
            result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["cls_result"] = result

            # Restore clean preview after inference finishes
            if preview_uri:
                preview_slot.markdown(
                    f'<div class="dc-preview-stage"><img src="{preview_uri}" alt="Preview daun durian" /></div>',
                    unsafe_allow_html=True,
                )

        res = st.session_state.get("cls_result")
        if res:
            resnet = res["predictions"]["ResNet50V2"]
            mobilenet = res["predictions"]["MobileNetV2"]
            cmp = res["comparison"]

            st.markdown(
                f'<div class="dc-section-head" style="display:flex;justify-content:space-between;align-items:center;">'
                f'<h2>Hasil Prediksi</h2>'
                f'<span class="dc-tag dc-tag-green">Selesai • {html.escape(res.get("timestamp", ""))}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.markdown(
                    f"""
                    <div class="dc-result-card resnet">
                      <div class="dc-result-top">
                        <span class="dc-tag dc-tag-green">ResNet50V2</span>
                        {_render_confidence_tag(resnet["confidence"], "emerald")}
                      </div>
                      <div class="dc-pred-summary">
                        <div>
                          <div class="dc-pred-caption">Prediksi Varietas</div>
                          <div class="dc-pred-name">{html.escape(resnet["predicted_class"])}</div>
                          <div class="mono" style="font-size:11px;color:#7d8a82;margin-top:3px;">Waktu: {resnet["inference_time_ms"]} ms</div>
                        </div>
                        <div style="text-align:right;">
                          <div class="dc-pred-caption">Confidence</div>
                          <div class="dc-pred-conf">{resnet["confidence"]:.2f}%</div>
                        </div>
                      </div>
                      {_render_prob_bars_html(resnet["probability_breakdown"], resnet["predicted_class"], "emerald")}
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
                    <div class="dc-result-card mobilenet">
                      <div class="dc-result-top">
                        <span class="dc-tag dc-tag-sage">MobileNetV2</span>
                        {_render_confidence_tag(mobilenet["confidence"], "sage")}
                      </div>
                      <div class="dc-pred-summary">
                        <div>
                          <div class="dc-pred-caption">Prediksi Varietas</div>
                          <div class="dc-pred-name">{html.escape(mobilenet["predicted_class"])}</div>
                          <div class="mono" style="font-size:11px;color:#7d8a82;margin-top:3px;">Waktu: {mobilenet["inference_time_ms"]} ms</div>
                        </div>
                        <div style="text-align:right;">
                          <div class="dc-pred-caption">Confidence</div>
                          <div class="dc-pred-conf">{mobilenet["confidence"]:.2f}%</div>
                        </div>
                      </div>
                      {_render_prob_bars_html(mobilenet["probability_breakdown"], mobilenet["predicted_class"], "sage")}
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

            agree_badge = (
                '<span class="dc-tag dc-tag-green">Prediksi Sama</span>'
                if cmp["agreement"]
                else '<span class="dc-tag dc-tag-warn">Prediksi Berbeda</span>'
            )
            warn_block = (
                f'<div class="dc-notice dc-notice-warn" style="margin:10px 0;">{html.escape(cmp["warning"])}</div>'
                if cmp.get("warning")
                else ""
            )
            st.markdown(
                f"""
                <div class="dc-card" style="margin-top:14px;">
                  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;">
                    <div>
                      <div style="font-size:15.5px;font-weight:700;color:#eef2ef;">Perbandingan Prediksi Kedua Model</div>
                      <div style="font-size:12.5px;color:#7d8a82;margin-top:2px;">Catatan: nilai confidence berbeda dengan akurasi pengujian keseluruhan</div>
                    </div>
                    {agree_badge}
                  </div>
                  {warn_block}
                  <div class="dc-cmp-grid">
                    <div class="dc-cmp-tile">
                      <div class="lbl">ResNet50V2</div>
                      <div class="val" style="color:#72cf96;">{html.escape(cmp["resnet_prediction"])} ({cmp["resnet_confidence"]:.2f}%)</div>
                    </div>
                    <div class="dc-cmp-tile">
                      <div class="lbl">MobileNetV2</div>
                      <div class="val" style="color:#b7d0c5;">{html.escape(cmp["mobilenet_prediction"])} ({cmp["mobilenet_confidence"]:.2f}%)</div>
                    </div>
                    <div class="dc-cmp-tile">
                      <div class="lbl">Confidence Tertinggi</div>
                      <div class="val">{html.escape(cmp["higher_confidence_model"])}</div>
                    </div>
                    <div class="dc-cmp-tile">
                      <div class="lbl">Selisih Confidence</div>
                      <div class="val mono">{cmp["confidence_difference"]:.2f} pp</div>
                    </div>
                  </div>
                  <div style="font-size:13.5px;color:#eef2ef;line-height:1.55;">{html.escape(cmp["conclusion"])}</div>
                  <div style="font-size:12px;color:#7d8a82;margin-top:6px;">{html.escape(cmp["confidence_note"])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div class="dc-notice"><strong>Perhatian:</strong> {html.escape(CLOSED_SET_WARNING)}</div>',
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # PAGE 3: UJI 4 GAMBAR EKSTERNAL
    # ------------------------------------------------------------------
    elif page == "public_testing":
        st.markdown(
            """
            <div class="dc-page-head">
              <div>
                <h1>Uji Publik — 4 Gambar Eksternal</h1>
                <p>Slot uji coba untuk 4 foto daun durian baru dari luar dataset (1 foto per varietas): <strong>Bawor</strong>, <strong>DuriHitam</strong>, <strong>MusangKing</strong>, dan <strong>SuperTembaga</strong>.</p>
              </div>
            </div>
            <div class="dc-notice dc-notice-warn">
              <strong>Catatan:</strong> Persentase pada halaman ini adalah <em>hasil uji coba eksternal terbatas (4 gambar)</em>, bukan akurasi testing resmi penelitian dataset.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "pt_results" not in st.session_state:
            st.session_state["pt_results"] = {}

        class_names = status["class_names"]

        batch_files = st.file_uploader(
            "Upload hingga 4 gambar sekaligus (opsional)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="pt_batch",
        )

        slot_files: Dict[int, Any] = {}
        slot_labels: Dict[int, str] = {}

        cols = st.columns(2, gap="medium")
        for idx, slot in enumerate(PUBLIC_TEST_SLOTS):
            sid = slot["id"]
            with cols[idx % 2]:
                with st.container(border=True):
                    res = st.session_state["pt_results"].get(sid)
                    pill_html = '<span class="dc-tag">Kosong</span>'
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

                    if res:
                        pill_html = '<span class="dc-tag dc-tag-green">Selesai</span>'
                    elif chosen is not None:
                        pill_html = '<span class="dc-tag dc-tag-sage">Siap Diuji</span>'

                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
                        f'<span class="mono" style="font-size:12px;font-weight:700;color:#eef2ef;">SLOT #{sid}</span>'
                        f'{pill_html}</div>',
                        unsafe_allow_html=True,
                    )

                    default_idx = class_names.index(slot["default_label"]) if slot["default_label"] in class_names else 0
                    slot_labels[sid] = st.selectbox(
                        f"Label asli Slot #{sid}",
                        options=class_names,
                        index=default_idx,
                        key=f"pt_label_{sid}",
                    )

                    if chosen is not None:
                        st.image(Image.open(io.BytesIO(chosen.getvalue())), use_container_width=True)

                    if res:
                        r = res["predictions"]["ResNet50V2"]
                        m = res["predictions"]["MobileNetV2"]
                        r_ok = r["predicted_class"] == slot_labels[sid]
                        m_ok = m["predicted_class"] == slot_labels[sid]
                        r_badge = f'<span class="dc-tag {"dc-tag-green" if r_ok else "dc-tag-err"}">{"Benar" if r_ok else "Salah"}</span>'
                        m_badge = f'<span class="dc-tag {"dc-tag-green" if m_ok else "dc-tag-err"}">{"Benar" if m_ok else "Salah"}</span>'
                        st.markdown(
                            f'<div style="background:#0c0f0d;border:1px solid #252d28;border-radius:6px;padding:9px 11px;font-size:12px;margin-top:6px;">'
                            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">'
                            f'<span style="color:#72cf96;font-weight:600;">ResNet50V2</span>'
                            f'<span><strong>{html.escape(r["predicted_class"])}</strong> <span class="mono" style="color:#b4bfb8;">({r["confidence"]:.1f}%)</span> {r_badge}</span></div>'
                            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                            f'<span style="color:#b7d0c5;font-weight:600;">MobileNetV2</span>'
                            f'<span><strong>{html.escape(m["predicted_class"])}</strong> <span class="mono" style="color:#b4bfb8;">({m["confidence"]:.1f}%)</span> {m_badge}</span></div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

        b_col1, b_col2, _ = st.columns([1.2, 1.0, 4.0], gap="small")
        with b_col1:
            run_all = st.button("Uji Semua Slot", type="primary", use_container_width=True)
        with b_col2:
            if st.button("Reset Hasil", type="secondary", use_container_width=True):
                st.session_state["pt_results"] = {}
                st.rerun()

        if run_all:
            if not status["ready"]:
                st.markdown(
                    '<div class="dc-notice dc-notice-err">Kedua model <span class="mono">.keras</span> harus termuat sebelum menjalankan pengujian.</div>',
                    unsafe_allow_html=True,
                )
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

        tested = list(st.session_state["pt_results"].values())
        if tested:
            st.markdown(
                '<div class="dc-section-head"><h2>Ringkasan Pengujian</h2><p>Rekap benar/salah berdasarkan label yang dimasukkan operator</p></div>',
                unsafe_allow_html=True,
            )
            r_ok_cnt = 0
            m_ok_cnt = 0
            rows = []
            tbl_html = []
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
                        "Label_Sebenarnya": true_lbl,
                        "ResNet50V2_Prediksi": r["predicted_class"],
                        "ResNet50V2_Confidence": f"{r['confidence']:.2f}%",
                        "ResNet50V2_Status": "Benar" if r_ok else "Salah",
                        "MobileNetV2_Prediksi": m["predicted_class"],
                        "MobileNetV2_Confidence": f"{m['confidence']:.2f}%",
                        "MobileNetV2_Status": "Benar" if m_ok else "Salah",
                    }
                )
                tbl_html.append(
                    f"<tr>"
                    f'<td class="mono">#{item["slot"]}</td>'
                    f"<td><strong>{html.escape(true_lbl)}</strong></td>"
                    f'<td>{html.escape(r["predicted_class"])} <span class="mono" style="color:#b4bfb8;">({r["confidence"]:.1f}%)</span> '
                    f'<span style="color:{"#72cf96" if r_ok else "#eb938d"};font-weight:700;">{"✓" if r_ok else "✗"}</span></td>'
                    f'<td>{html.escape(m["predicted_class"])} <span class="mono" style="color:#b4bfb8;">({m["confidence"]:.1f}%)</span> '
                    f'<span style="color:{"#72cf96" if m_ok else "#eb938d"};font-weight:700;">{"✓" if m_ok else "✗"}</span></td>'
                    f"</tr>"
                )
            n = len(tested)
            r_wrong = n - r_ok_cnt
            m_wrong = n - m_ok_cnt

            st.markdown(
                f"""
                <div class="dc-grid-4">
                  <div class="dc-stat-card">
                    <div class="dc-stat-label">ResNet50V2 Benar / Salah</div>
                    <div class="dc-stat-val"><span style="color:#72cf96;">{r_ok_cnt}</span> / <span style="color:#eb938d;">{r_wrong}</span></div>
                    <div class="dc-stat-sub">Dari {n} gambar</div>
                  </div>
                  <div class="dc-stat-card">
                    <div class="dc-stat-label">Keberhasilan ResNet50V2</div>
                    <div class="dc-stat-val green">{(r_ok_cnt / n) * 100:.1f}%</div>
                    <div class="dc-stat-sub">Uji eksternal terbatas</div>
                  </div>
                  <div class="dc-stat-card">
                    <div class="dc-stat-label">MobileNetV2 Benar / Salah</div>
                    <div class="dc-stat-val"><span style="color:#b7d0c5;">{m_ok_cnt}</span> / <span style="color:#eb938d;">{m_wrong}</span></div>
                    <div class="dc-stat-sub">Dari {n} gambar</div>
                  </div>
                  <div class="dc-stat-card">
                    <div class="dc-stat-label">Keberhasilan MobileNetV2</div>
                    <div class="dc-stat-val sage">{(m_ok_cnt / n) * 100:.1f}%</div>
                    <div class="dc-stat-sub">Uji eksternal terbatas</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            ch_col, tb_col = st.columns(2, gap="medium")
            with ch_col:
                fig_pt = plot_public_test_bars(r_ok_cnt, r_wrong, m_ok_cnt, m_wrong)
                st.pyplot(fig_pt, use_container_width=True)
                plt.close(fig_pt)
            with tb_col:
                st.markdown(
                    f"""
                    <div class="dc-card">
                      <div style="font-size:15.5px;font-weight:700;margin-bottom:10px;">Tabel Rekap Slot</div>
                      <div class="dc-table-wrap">
                        <table class="dc-table">
                          <thead><tr><th>Slot</th><th>Label Asli</th><th>ResNet50V2</th><th>MobileNetV2</th></tr></thead>
                          <tbody>{"".join(tbl_html)}</tbody>
                        </table>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export Laporan CSV",
                    data=csv_bytes,
                    file_name="laporan_public_testing_4_gambar.csv",
                    mime="text/csv",
                )

    # ------------------------------------------------------------------
    # PAGE 4: SAMPLING & HASIL COLAB
    # ------------------------------------------------------------------
    elif page == "hasil_uji":
        st.markdown(
            """
            <div class="dc-page-head">
              <div>
                <h1>Sampling Data &amp; Hasil Uji Google Colab</h1>
                <p>Halaman ringkasan berisi total jumlah dataset, pembagian train/validation/test, contoh sampling gambar, serta grafik evaluasi (kurva accuracy/loss dan confusion matrix) langsung dari notebook Google Colab.</p>
              </div>
              <span class="dc-tag dc-tag-green">Data Tersedia</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 1. Total & Split Dataset
        totals = dataset_data["totals"]
        ratio = dataset_data["split_ratio"]
        st.markdown(
            f"""
            <div class="dc-section-head" style="margin-top:0;">
              <h2>1. Total Jumlah &amp; Pembagian Dataset</h2>
              <p>Rasio split penelitian: <strong>{ratio["training"]}% Training</strong>, <strong>{ratio["validation"]}% Validation</strong>, dan <strong>{ratio["testing"]}% Testing</strong></p>
            </div>
            <div class="dc-grid-4">
              <div class="dc-stat-card">
                <div class="dc-stat-label">Total Dataset</div>
                <div class="dc-stat-val green">{totals["grand_total"]} citra</div>
                <div class="dc-stat-sub">4 kelas varietas durian</div>
              </div>
              <div class="dc-stat-card">
                <div class="dc-stat-label">Training ({ratio["training"]}%)</div>
                <div class="dc-stat-val">{totals["train"]}</div>
                <div class="dc-stat-sub">Data latih model</div>
              </div>
              <div class="dc-stat-card">
                <div class="dc-stat-label">Validation ({ratio["validation"]}%)</div>
                <div class="dc-stat-val">{totals["validation"]}</div>
                <div class="dc-stat-sub">Pantau overfitting tiap epoch</div>
              </div>
              <div class="dc-stat-card">
                <div class="dc-stat-label">Testing ({ratio["testing"]}%)</div>
                <div class="dc-stat-val">{totals["test"]}</div>
                <div class="dc-stat-sub">Evaluasi akhir model</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ds_rows_html = []
        for idx, v in enumerate(dataset_data["varieties"]):
            ds_rows_html.append(
                f"<tr>"
                f'<td class="mono" style="color:#72cf96;">{status["class_indices"].get(v["name"], idx)}</td>'
                f'<td><strong>{html.escape(v["name"])}</strong></td>'
                f'<td class="mono">{v["train"] if v["train"] is not None else "—"}</td>'
                f'<td class="mono">{v["validation"] if v["validation"] is not None else "—"}</td>'
                f'<td class="mono">{v["test"] if v["test"] is not None else "—"}</td>'
                f'<td class="mono"><strong>{v["total"] if v["total"] is not None else "—"}</strong></td>'
                f"</tr>"
            )
        ds_rows_html.append(
            f'<tr class="total-row">'
            f'<td colspan="2">Total Keseluruhan</td>'
            f'<td class="mono">{totals["train"]}</td>'
            f'<td class="mono">{totals["validation"]}</td>'
            f'<td class="mono">{totals["test"]}</td>'
            f'<td class="mono" style="color:#72cf96;">{totals["grand_total"]}</td>'
            f"</tr>"
        )
        st.markdown(
            f"""
            <div class="dc-card">
              <div style="font-size:13px;font-weight:600;color:#eef2ef;">Proporsi Pembagian Dataset</div>
              <div class="dc-split-bar">
                <div style="width:{ratio["training"]}%;background:#1e8e4c;"></div>
                <div style="width:{ratio["validation"]}%;background:#497e67;"></div>
                <div style="width:{ratio["testing"]}%;background:#8aa89b;"></div>
              </div>
              <div class="dc-split-legend">
                <span><i class="dc-swatch" style="background:#1e8e4c;"></i>Training ({ratio["training"]}%)</span>
                <span><i class="dc-swatch" style="background:#497e67;"></i>Validation ({ratio["validation"]}%)</span>
                <span><i class="dc-swatch" style="background:#8aa89b;"></i>Testing ({ratio["testing"]}%)</span>
              </div>
              <div class="dc-table-wrap">
                <table class="dc-table">
                  <thead><tr><th>Indeks</th><th>Kelas Varietas</th><th>Training</th><th>Validation</th><th>Testing</th><th>Total</th></tr></thead>
                  <tbody>{"".join(ds_rows_html)}</tbody>
                </table>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Sampling Data Citra Daun
        st.markdown(
            '<div class="dc-section-head"><h2>2. Sampling Data Citra Daun</h2><p>Visualisasi 12 sampel citra langsung dari output Google Colab (Cell 12 notebook)</p></div>',
            unsafe_allow_html=True,
        )
        _render_colab_frame(
            colab_images.get("dataset_samples"),
            "Sampel Citra Dataset Daun Durian (4 Varietas)",
            "dataset_samples.png",
            "/static/images/colab/dataset_samples.png",
        )

        # 3. Kurva Accuracy & Loss
        st.markdown(
            '<div class="dc-section-head"><h2>3. Kurva Training &amp; Validation (Accuracy &amp; Loss)</h2><p>Output asli Matplotlib dari Google Colab</p></div>',
            unsafe_allow_html=True,
        )
        k1, k2 = st.columns(2, gap="medium")
        with k1:
            _render_colab_frame(
                colab_images.get("resnet50v2_curve"),
                "ResNet50V2 — Accuracy & Loss Curve",
                "resnet50v2_curve.png",
                "/static/images/colab/resnet50v2_curve.png",
            )
        with k2:
            _render_colab_frame(
                colab_images.get("mobilenetv2_curve"),
                "MobileNetV2 — Accuracy & Loss Curve",
                "mobilenetv2_curve.png",
                "/static/images/colab/mobilenetv2_curve.png",
            )

        # 4. Confusion Matrix
        st.markdown(
            '<div class="dc-section-head"><h2>4. Confusion Matrix</h2><p>Evaluasi klasifikasi per kelas pada data testing (baris: label asli, kolom: prediksi model)</p></div>',
            unsafe_allow_html=True,
        )
        cm1, cm2 = st.columns(2, gap="medium")
        with cm1:
            _render_colab_frame(
                colab_images.get("resnet50v2_cm"),
                "Confusion Matrix — ResNet50V2",
                "resnet50v2_cm.png",
                "/static/images/colab/resnet50v2_cm.png",
            )
        with cm2:
            _render_colab_frame(
                colab_images.get("mobilenetv2_cm"),
                "Confusion Matrix — MobileNetV2",
                "mobilenetv2_cm.png",
                "/static/images/colab/mobilenetv2_cm.png",
            )

        # 5. Ringkasan Metrik Evaluasi Testing
        st.markdown(
            '<div class="dc-section-head"><h2>5. Ringkasan Metrik Evaluasi Testing</h2><p>Hasil akhir pengujian dari Google Colab (bukan angka dummy)</p></div>',
            unsafe_allow_html=True,
        )
        t_col, g_col = st.columns(2, gap="medium")
        with t_col:
            r = eval_data["models"]["ResNet50V2"]
            m = eval_data["models"]["MobileNetV2"]
            st.markdown(
                f"""
                <div class="dc-card">
                  <div style="font-size:15.5px;font-weight:700;margin-bottom:12px;">Tabel Metrik</div>
                  <div class="dc-table-wrap">
                    <table class="dc-table">
                      <thead><tr><th>Metrik</th><th>ResNet50V2</th><th>MobileNetV2</th></tr></thead>
                      <tbody>
                        <tr><td><strong>Accuracy</strong></td><td class="mono">{r["accuracy"]:.2f}%</td><td class="mono">{m["accuracy"]:.2f}%</td></tr>
                        <tr><td><strong>Precision (weighted)</strong></td><td class="mono">{r["precision"]:.2f}%</td><td class="mono">{m["precision"]:.2f}%</td></tr>
                        <tr><td><strong>Recall (weighted)</strong></td><td class="mono">{r["recall"]:.2f}%</td><td class="mono">{m["recall"]:.2f}%</td></tr>
                        <tr><td><strong>F1-Score (weighted)</strong></td><td class="mono">{r["f1_score"]:.2f}%</td><td class="mono">{m["f1_score"]:.2f}%</td></tr>
                        <tr><td><strong>Training Time</strong></td><td class="mono">{html.escape(r["training_time_display"] or "-")}</td><td class="mono">{html.escape(m["training_time_display"] or "-")}</td></tr>
                      </tbody>
                    </table>
                  </div>
                  <div style="font-size:12.5px;color:#7d8a82;margin-top:12px;line-height:1.55;">
                    <strong style="color:#b4bfb8;">Parameter Training:</strong> Transfer Learning (ImageNet), 224×224 px (RGB), Adam, LR 0.00005, 15 epoch, split 70% Train / 15% Val / 15% Test.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g_col:
            _render_colab_frame(
                colab_images.get("comparison_chart"),
                "Perbandingan Metrik Evaluasi (Google Colab)",
                "comparison_chart.png",
                "/static/images/colab/comparison_chart.png",
            )

    # Footer
    st.markdown(
        f"""
        <div class="dc-footer">
          <div class="dc-footer-note"><strong>Catatan:</strong> {html.escape(CLOSED_SET_WARNING)}</div>
          <div>© {datetime.now().year} <strong>Durian Checker</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
