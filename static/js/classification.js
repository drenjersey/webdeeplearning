/* ==========================================================================
   DURIAN VISION AI — Single Image Dual-Model Classification Logic
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  const UI = window.DurianUI;
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("imageInput");
  const browseBtn = document.getElementById("browseBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resetBtn = document.getElementById("resetBtn");
  const uploadHintText = document.getElementById("uploadHintText");

  const previewEmpty = document.getElementById("previewEmpty");
  const previewImage = document.getElementById("previewImage");
  const previewStatusPill = document.getElementById("previewStatusPill");
  const scanOverlay = document.getElementById("scanOverlay");
  const metaFileName = document.getElementById("metaFileName");
  const metaFileSize = document.getElementById("metaFileSize");
  const metaDimensions = document.getElementById("metaDimensions");

  const errorBox = document.getElementById("errorBox");
  const errorTitle = document.getElementById("errorTitle");
  const errorMessage = document.getElementById("errorMessage");
  const errorHint = document.getElementById("errorHint");

  const resultsSection = document.getElementById("resultsSection");
  let selectedFile = null;
  let objectUrl = null;
  let resnetChart = null;
  let mobilenetChart = null;

  function showError(title, message, hint = "") {
    errorTitle.textContent = title;
    errorMessage.textContent = message;
    errorHint.textContent = hint;
    errorBox.classList.remove("hidden");
  }

  function hideError() {
    errorBox.classList.add("hidden");
  }

  function clearSelection() {
    selectedFile = null;
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    fileInput.value = "";
    previewImage.classList.add("hidden");
    previewImage.removeAttribute("src");
    previewEmpty.classList.remove("hidden");
    previewStatusPill.textContent = "Menunggu Gambar";
    previewStatusPill.className = "tag";
    metaFileName.textContent = "—";
    metaFileSize.textContent = "—";
    metaDimensions.textContent = "—";
    analyzeBtn.disabled = true;
    resetBtn.disabled = true;
    uploadHintText.textContent = "Pilih gambar daun durian terlebih dahulu untuk mengaktifkan analisis.";
    resultsSection.classList.add("hidden");
    hideError();
  }

  function handleFile(file) {
    hideError();
    const check = UI.validateImageFile(file);
    if (!check.valid) {
      showError("Validasi File Gagal", check.message);
      UI.showToast(check.message, "error");
      return;
    }

    if (objectUrl) URL.revokeObjectURL(objectUrl);
    selectedFile = file;
    objectUrl = URL.createObjectURL(file);

    previewImage.onload = () => {
      metaDimensions.textContent = `${previewImage.naturalWidth}×${previewImage.naturalHeight} px`;
    };
    previewImage.onerror = () => {
      clearSelection();
      showError("Gambar Rusak", "File tidak dapat ditampilkan sebagai gambar yang valid.");
    };

    previewImage.src = objectUrl;
    previewImage.classList.remove("hidden");
    previewEmpty.classList.add("hidden");
    previewStatusPill.textContent = "Siap Dianalisis";
    previewStatusPill.className = "tag tag-green";
    metaFileName.textContent = file.name.length > 28 ? file.name.slice(0, 25) + "..." : file.name;
    metaFileSize.textContent = UI.formatBytes(file.size);
    analyzeBtn.disabled = false;
    resetBtn.disabled = false;
    uploadHintText.textContent = "Klik ANALYZE IMAGE untuk memproses citra dengan ResNet50V2 & MobileNetV2.";
    resultsSection.classList.add("hidden");
  }

  // Trigger file browser
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFile(fileInput.files[0]);
    }
  });

  // Drag & Drop events
  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files[0]) {
      handleFile(dt.files[0]);
    }
  });

  resetBtn.addEventListener("click", clearSelection);

  function renderProbBars(containerId, breakdown, topLabel, colorClass) {
    const container = document.getElementById(containerId);
    container.innerHTML = "";
    breakdown.forEach((item) => {
      const isTop = item.label === topLabel;
      const row = document.createElement("div");
      row.innerHTML = `
        <div class="prob-row-head">
          <span style="font-weight:${isTop ? "700" : "500"};color:${isTop ? "#fff" : "var(--text-secondary)"};">
            ${UI.escapeHtml(item.label)}
          </span>
          <span class="mono" style="font-weight:${isTop ? "700" : "500"};">
            ${item.probability.toFixed(2)}%
          </span>
        </div>
        <div class="prob-track">
          <div class="prob-fill ${isTop ? colorClass : "muted"}" data-target="${item.probability}"></div>
        </div>
      `;
      container.appendChild(row);
    });
    // Trigger smooth CSS width animation
    requestAnimationFrame(() => {
      container.querySelectorAll(".prob-fill").forEach((bar) => {
        bar.style.width = `${Math.max(0, Math.min(100, Number(bar.dataset.target)))}%`;
      });
    });
  }

  function renderProbChart(canvasId, prevChart, breakdown, topLabel, primaryColor) {
    if (prevChart) prevChart.destroy();
    if (typeof window.Chart === "undefined") {
      return null;
    }
    UI.applyChartDefaults();
    const canvas = document.getElementById(canvasId);
    const labels = breakdown.map((d) => d.label);
    const values = breakdown.map((d) => d.probability);
    const bgColors = breakdown.map((d) =>
      d.label === topLabel ? primaryColor : "#cbd5d1"
    );

    return new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Probabilitas (%)",
            data: values,
            backgroundColor: bgColors,
            borderColor: breakdown.map((d) =>
              d.label === topLabel ? "#14532d" : "#9ca3af"
            ),
            borderWidth: 1,
            borderRadius: 0,
            barPercentage: 0.65,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => ` ${ctx.parsed.x.toFixed(2)}%`,
            },
          },
        },
        scales: {
          x: {
            min: 0,
            max: 100,
            ticks: { color: "#374151", callback: (v) => `${v}%` },
            grid: { color: "#e5e7eb" },
            title: { display: true, text: "Probabilitas (%)", color: "#111827" },
          },
          y: {
            ticks: { color: "#111827" },
            grid: { display: false },
          },
        },
      },
    });
  }

  function renderModelCard(prefix, pred, colorClass, primaryHex) {
    document.getElementById(`${prefix}PredLabel`).textContent = pred.predicted_class;
    document.getElementById(`${prefix}Confidence`).textContent = `${pred.confidence.toFixed(2)}%`;
    document.getElementById(`${prefix}Latency`).textContent = `${pred.inference_time_ms} ms`;

    const badge = document.getElementById(`${prefix}StatusBadge`);
    if (pred.confidence >= 80) {
      badge.textContent = "Keyakinan Tinggi";
      badge.className = `tag ${colorClass === "emerald" ? "tag-green" : "tag-sage"}`;
    } else if (pred.confidence >= 55) {
      badge.textContent = "Keyakinan Sedang";
      badge.className = "tag tag-warn";
    } else {
      badge.textContent = "Keyakinan Rendah";
      badge.className = "tag tag-err";
    }

    renderProbBars(`${prefix}ProbList`, pred.probability_breakdown, pred.predicted_class, colorClass);
    return renderProbChart(
      `${prefix}Chart`,
      prefix === "resnet" ? resnetChart : mobilenetChart,
      pred.probability_breakdown,
      pred.predicted_class,
      primaryHex
    );
  }

  function renderResults(data) {
    const resnet = data.predictions.ResNet50V2;
    const mobilenet = data.predictions.MobileNetV2;
    const cmp = data.comparison;

    document.getElementById("resultTimestampPill").textContent =
      `Selesai • ${data.timestamp ? data.timestamp.replace("T", " ") : "Live"}`;

    resnetChart = renderModelCard("resnet", resnet, "emerald", "#1f8f4e");
    mobilenetChart = renderModelCard("mobilenet", mobilenet, "cyan", "#5d8273");

    // Comparison section
    const agreementBadge = document.getElementById("agreementBadge");
    const disWarn = document.getElementById("disagreementWarning");
    const disWarnText = document.getElementById("disagreementWarningText");

    if (cmp.agreement) {
      agreementBadge.textContent = "Prediksi Sama";
      agreementBadge.className = "tag tag-green";
      disWarn.classList.add("hidden");
    } else {
      agreementBadge.textContent = "Prediksi Berbeda";
      agreementBadge.className = "tag tag-warn";
      disWarnText.textContent = cmp.warning;
      disWarn.classList.remove("hidden");
    }

    document.getElementById("cmpResnetPred").textContent =
      `${cmp.resnet_prediction} (${cmp.resnet_confidence.toFixed(2)}%)`;
    document.getElementById("cmpMobilenetPred").textContent =
      `${cmp.mobilenet_prediction} (${cmp.mobilenet_confidence.toFixed(2)}%)`;
    document.getElementById("cmpHigherModel").textContent = cmp.higher_confidence_model;
    document.getElementById("cmpDiff").textContent = `${cmp.confidence_difference.toFixed(2)} pp`;
    document.getElementById("cmpConclusion").textContent = cmp.conclusion;
    document.getElementById("cmpNote").textContent = cmp.confidence_note;

    resultsSection.classList.remove("hidden");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    hideError();

    analyzeBtn.disabled = true;
    resetBtn.disabled = true;
    scanOverlay.classList.add("active");
    previewStatusPill.textContent = "Memproses...";
    previewStatusPill.className = "tag tag-warn";

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        const title =
          data.code === "MODEL_NOT_READY"
            ? "Model Deep Learning Belum Tersedia"
            : "Gagal Menganalisis Gambar";
        showError(title, data.error || "Terjadi kesalahan pada server.", data.hint || "");
        UI.showToast(data.error || "Gagal memproses gambar.", "error", 5500);
        previewStatusPill.textContent = data.code === "MODEL_NOT_READY" ? "Model Belum Siap" : "Gagal";
        previewStatusPill.className = "tag tag-err";
        return;
      }

      renderResults(data);
      previewStatusPill.textContent = "Analisis Selesai";
      previewStatusPill.className = "tag tag-green";
      UI.showToast("Prediksi kedua model berhasil diselesaikan.", "success");
    } catch (err) {
      showError(
        "Koneksi Gagal",
        "Tidak dapat terhubung ke backend Flask. Pastikan server 'python app.py' sedang berjalan.",
        String(err)
      );
      previewStatusPill.textContent = "Error Koneksi";
      previewStatusPill.className = "tag tag-err";
    } finally {
      scanOverlay.classList.remove("active");
      analyzeBtn.disabled = !selectedFile;
      resetBtn.disabled = !selectedFile;
    }
  });
});
