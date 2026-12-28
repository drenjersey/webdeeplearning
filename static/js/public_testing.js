/* ==========================================================================
   DURIAN VISION AI — Public Testing (6-Image External Validation)
   Slot wajib: Bawor (2), DuriHitam (1), MusangKing (2), SuperTembaga (1)
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  const UI = window.DurianUI;
  const CLASSES = (window.DURIAN_CONFIG && window.DURIAN_CONFIG.classNames) || [
    "Bawor",
    "DuriHitam",
    "MusangKing",
    "SuperTembaga",
  ];

  const INITIAL_SLOTS = [
    { id: 1, defaultLabel: "Bawor", file: null, previewUrl: null, result: null, loading: false, error: null, errorCode: null },
    { id: 2, defaultLabel: "Bawor", file: null, previewUrl: null, result: null, loading: false, error: null, errorCode: null },
    { id: 3, defaultLabel: "DuriHitam", file: null, previewUrl: null, result: null, loading: false, error: null, errorCode: null },
    { id: 4, defaultLabel: "MusangKing", file: null, previewUrl: null, result: null, loading: false, error: null, errorCode: null },
    { id: 5, defaultLabel: "MusangKing", file: null, previewUrl: null, result: null, loading: false, error: null, errorCode: null },
    { id: 6, defaultLabel: "SuperTembaga", file: null, previewUrl: null, result: null, loading: false, error: null, errorCode: null },
  ].map((s) => ({ ...s, trueLabel: s.defaultLabel }));

  const slotsContainer = document.getElementById("slotsContainer");
  const batchUploadBtn = document.getElementById("batchUploadBtn");
  const batchUploadInput = document.getElementById("batchUploadInput");
  const runAllSlotsBtn = document.getElementById("runAllSlotsBtn");
  const resetAllSlotsBtn = document.getElementById("resetAllSlotsBtn");
  const exportReportBtn = document.getElementById("exportReportBtn");
  const ptErrorBox = document.getElementById("ptErrorBox");
  const ptErrorText = document.getElementById("ptErrorText");

  let ptChart = null;

  function showPtError(msg) {
    ptErrorText.textContent = msg;
    ptErrorBox.classList.remove("hidden");
  }
  function hidePtError() {
    ptErrorBox.classList.add("hidden");
  }

  function updateGlobalButtons() {
    const hasAnyFile = INITIAL_SLOTS.some((s) => Boolean(s.file));
    const hasAnyLoading = INITIAL_SLOTS.some((s) => s.loading);
    runAllSlotsBtn.disabled = !hasAnyFile || hasAnyLoading;
    const hasAnyResult = INITIAL_SLOTS.some((s) => Boolean(s.result));
    exportReportBtn.classList.toggle("hidden", !hasAnyResult);
  }

  function renderSlots() {
    slotsContainer.innerHTML = "";
    INITIAL_SLOTS.forEach((slot) => {
      const card = document.createElement("article");
      card.className = "card slot-card";

      const optionsHtml = CLASSES.map(
        (c) => `<option value="${UI.escapeHtml(c)}" ${c === slot.trueLabel ? "selected" : ""}>${UI.escapeHtml(c)}</option>`
      ).join("");

      let statusPill = `<span class="tag">Kosong</span>`;
      if (slot.loading) {
        statusPill = `<span class="tag tag-warn">Menguji...</span>`;
      } else if (slot.error) {
        statusPill = `<span class="tag tag-err">Error</span>`;
      } else if (slot.result) {
        statusPill = `<span class="tag tag-green">Selesai</span>`;
      } else if (slot.file) {
        statusPill = `<span class="tag tag-sage">Siap Diuji</span>`;
      }

      let resultHtml = "";
      if (slot.error) {
        resultHtml = `<div class="slot-result-box" style="border-color:var(--red-border);color:#f0b0ab;">${UI.escapeHtml(slot.error)}</div>`;
      } else if (slot.result) {
        const r = slot.result.predictions.ResNet50V2;
        const m = slot.result.predictions.MobileNetV2;
        const rOk = slot.result.evaluation.ResNet50V2_correct;
        const mOk = slot.result.evaluation.MobileNetV2_correct;
        resultHtml = `
          <div class="slot-result-box">
            <div class="slot-result-row">
              <span class="text-green" style="font-weight:600;">ResNet50V2</span>
              <span>
                <strong>${UI.escapeHtml(r.predicted_class)}</strong>
                <span class="mono text-2">(${r.confidence.toFixed(1)}%)</span>
                <span class="tag ${rOk ? "tag-green" : "tag-err"}" style="padding:1px 6px;font-size:10.5px;margin-left:3px;">
                  ${rOk ? "Benar" : "Salah"}
                </span>
              </span>
            </div>
            <div class="slot-result-row">
              <span class="text-sage" style="font-weight:600;">MobileNetV2</span>
              <span>
                <strong>${UI.escapeHtml(m.predicted_class)}</strong>
                <span class="mono text-2">(${m.confidence.toFixed(1)}%)</span>
                <span class="tag ${mOk ? "tag-green" : "tag-err"}" style="padding:1px 6px;font-size:10.5px;margin-left:3px;">
                  ${mOk ? "Benar" : "Salah"}
                </span>
              </span>
            </div>
          </div>
        `;
      }

      card.innerHTML = `
        <div class="slot-head">
          <span class="slot-number">SLOT #${slot.id}</span>
          ${statusPill}
        </div>

        <input type="file" class="hidden" data-slot-input="${slot.id}" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" />
        <div class="slot-preview" data-slot-trigger="${slot.id}" role="button" tabindex="0">
          ${
            slot.previewUrl
              ? `<img src="${slot.previewUrl}" alt="Gambar pengujian slot ${slot.id}" />`
              : `<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" style="opacity:0.45;margin-bottom:6px;">
                   <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                   <polyline points="17 8 12 3 7 8" /><line x1="12" y1="3" x2="12" y2="15" />
                 </svg>
                 <span style="font-size:12px;color:var(--text-secondary);">Klik untuk unggah gambar <strong>${UI.escapeHtml(slot.defaultLabel)}</strong></span>`
          }
        </div>

        <div>
          <label style="display:block;font-size:11px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.05em;margin-bottom:4px;">
            Label Varietas Sebenarnya (Operator)
          </label>
          <select class="slot-select" data-slot-label="${slot.id}">
            ${optionsHtml}
          </select>
        </div>

        ${resultHtml}

        <div style="display:flex;gap:8px;margin-top:auto;">
          <button type="button" class="btn btn-primary btn-sm" style="flex:1;" data-slot-run="${slot.id}" ${!slot.file || slot.loading ? "disabled" : ""}>
            ${slot.loading ? "Memproses..." : "Uji Slot"}
          </button>
          <button type="button" class="btn btn-ghost btn-sm" data-slot-clear="${slot.id}" ${!slot.file && !slot.result ? "disabled" : ""}>
            Hapus
          </button>
        </div>
      `;

      slotsContainer.appendChild(card);
    });

    bindSlotEvents();
    updateGlobalButtons();
  }

  function assignFileToSlot(slot, file) {
    const check = UI.validateImageFile(file);
    if (!check.valid) {
      UI.showToast(`Slot #${slot.id}: ${check.message}`, "error");
      return false;
    }
    if (slot.previewUrl) URL.revokeObjectURL(slot.previewUrl);
    slot.file = file;
    slot.previewUrl = URL.createObjectURL(file);
    slot.result = null;
    slot.error = null;
    slot.errorCode = null;
    return true;
  }

  async function runSlot(slot) {
    if (!slot.file) return;
    hidePtError();
    slot.loading = true;
    slot.error = null;
    slot.errorCode = null;
    renderSlots();

    const fd = new FormData();
    fd.append("image", slot.file);
    fd.append("true_label", slot.trueLabel);

    try {
      const resp = await fetch("/api/public-test-slot", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        slot.error = data.error || "Gagal menguji slot.";
        slot.errorCode = data.code || null;
        if (data.code === "MODEL_NOT_READY") {
          showPtError(data.error);
        }
        return;
      }
      slot.result = data;
    } catch (err) {
      slot.error = "Tidak dapat terhubung ke server Flask.";
      slot.errorCode = "NETWORK_ERROR";
      showPtError(slot.error);
    } finally {
      slot.loading = false;
      renderSlots();
      updateSummary();
    }
  }

  function updateSummary() {
    const tested = INITIAL_SLOTS.filter((s) => Boolean(s.result));
    let rCorrect = 0, rWrong = 0, mCorrect = 0, mWrong = 0;

    tested.forEach((s) => {
      if (s.result.evaluation.ResNet50V2_correct) rCorrect++;
      else rWrong++;
      if (s.result.evaluation.MobileNetV2_correct) mCorrect++;
      else mWrong++;
    });

    const n = tested.length;
    document.getElementById("ptResnetCorrect").textContent = rCorrect;
    document.getElementById("ptResnetWrong").textContent = rWrong;
    document.getElementById("ptMobilenetCorrect").textContent = mCorrect;
    document.getElementById("ptMobilenetWrong").textContent = mWrong;
    document.getElementById("ptTestedCountA").textContent = n;
    document.getElementById("ptTestedCountB").textContent = n;

    document.getElementById("ptResnetRate").textContent =
      n > 0 ? `${((rCorrect / n) * 100).toFixed(1)}%` : "—";
    document.getElementById("ptMobilenetRate").textContent =
      n > 0 ? `${((mCorrect / n) * 100).toFixed(1)}%` : "—";

    const tbody = document.getElementById("ptSummaryBody");
    if (n === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="text-muted" style="text-align:center;padding:24px;">Belum ada gambar eksternal yang diuji.</td></tr>`;
    } else {
      tbody.innerHTML = tested
        .map((s) => {
          const r = s.result.predictions.ResNet50V2;
          const m = s.result.predictions.MobileNetV2;
          const rOk = s.result.evaluation.ResNet50V2_correct;
          const mOk = s.result.evaluation.MobileNetV2_correct;
          return `
            <tr>
              <td class="mono">#${s.id}</td>
              <td><strong>${UI.escapeHtml(s.trueLabel)}</strong></td>
              <td>
                ${UI.escapeHtml(r.predicted_class)} <span class="mono text-2">(${r.confidence.toFixed(1)}%)</span>
                <span class="${rOk ? "text-green" : "text-err"}" style="font-weight:700;">${rOk ? "✓" : "✗"}</span>
              </td>
              <td>
                ${UI.escapeHtml(m.predicted_class)} <span class="mono text-2">(${m.confidence.toFixed(1)}%)</span>
                <span class="${mOk ? "text-green" : "text-err"}" style="font-weight:700;">${mOk ? "✓" : "✗"}</span>
              </td>
            </tr>
          `;
        })
        .join("");
    }

    renderChart(rCorrect, rWrong, mCorrect, mWrong);
    updateGlobalButtons();
  }

  function renderChart(rCorrect, rWrong, mCorrect, mWrong) {
    if (typeof window.Chart === "undefined") return;
    UI.applyChartDefaults();
    if (ptChart) ptChart.destroy();
    const ctx = document.getElementById("publicTestChart");
    ptChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["ResNet50V2", "MobileNetV2"],
        datasets: [
          {
            label: "Benar",
            data: [rCorrect, mCorrect],
            backgroundColor: "#1e8e4c",
            borderColor: "#14532d",
            borderWidth: 1,
          },
          {
            label: "Salah",
            data: [rWrong, mWrong],
            backgroundColor: "#c94c45",
            borderColor: "#7f1d1d",
            borderWidth: 1,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            suggestedMax: 6,
            ticks: { stepSize: 1, color: "#374151" },
            grid: { color: "#e5e7eb" },
            title: { display: true, text: "Jumlah Gambar", color: "#111827" },
          },
          x: {
            ticks: { color: "#111827" },
            grid: { display: false },
          },
        },
        plugins: {
          legend: { position: "bottom", labels: { color: "#111827" } },
        },
      },
    });
  }

  function bindSlotEvents() {
    document.querySelectorAll("[data-slot-trigger]").forEach((el) => {
      const id = Number(el.dataset.slotTrigger);
      const input = document.querySelector(`[data-slot-input="${id}"]`);
      el.addEventListener("click", () => input.click());
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          input.click();
        }
      });
      ["dragenter", "dragover"].forEach((evtName) => {
        el.addEventListener(evtName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          el.style.borderColor = "var(--emerald)";
        });
      });
      ["dragleave", "drop"].forEach((evtName) => {
        el.addEventListener(evtName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          el.style.borderColor = "";
        });
      });
      el.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        if (dt && dt.files && dt.files[0]) {
          const slot = INITIAL_SLOTS.find((s) => s.id === id);
          if (assignFileToSlot(slot, dt.files[0])) {
            renderSlots();
          }
        }
      });
    });

    document.querySelectorAll("[data-slot-input]").forEach((input) => {
      const id = Number(input.dataset.slotInput);
      input.addEventListener("change", () => {
        if (input.files && input.files[0]) {
          const slot = INITIAL_SLOTS.find((s) => s.id === id);
          if (assignFileToSlot(slot, input.files[0])) {
            renderSlots();
          }
        }
      });
    });

    document.querySelectorAll("[data-slot-label]").forEach((sel) => {
      const id = Number(sel.dataset.slotLabel);
      sel.addEventListener("change", () => {
        const slot = INITIAL_SLOTS.find((s) => s.id === id);
        slot.trueLabel = sel.value;
        if (slot.result) {
          slot.result.true_label = sel.value;
          slot.result.evaluation.ResNet50V2_correct =
            slot.result.predictions.ResNet50V2.predicted_class === sel.value;
          slot.result.evaluation.MobileNetV2_correct =
            slot.result.predictions.MobileNetV2.predicted_class === sel.value;
          renderSlots();
          updateSummary();
        }
      });
    });

    document.querySelectorAll("[data-slot-run]").forEach((btn) => {
      const id = Number(btn.dataset.slotRun);
      btn.addEventListener("click", () => {
        const slot = INITIAL_SLOTS.find((s) => s.id === id);
        runSlot(slot);
      });
    });

    document.querySelectorAll("[data-slot-clear]").forEach((btn) => {
      const id = Number(btn.dataset.slotClear);
      btn.addEventListener("click", () => {
        const slot = INITIAL_SLOTS.find((s) => s.id === id);
        if (slot.previewUrl) URL.revokeObjectURL(slot.previewUrl);
        slot.file = null;
        slot.previewUrl = null;
        slot.result = null;
        slot.error = null;
        renderSlots();
        updateSummary();
      });
    });
  }

  batchUploadBtn.addEventListener("click", () => batchUploadInput.click());
  batchUploadInput.addEventListener("change", () => {
    const files = Array.from(batchUploadInput.files || []).slice(0, 6);
    if (!files.length) return;
    let added = 0;
    files.forEach((file, idx) => {
      const slot = INITIAL_SLOTS[idx];
      if (slot && assignFileToSlot(slot, file)) added++;
    });
    batchUploadInput.value = "";
    renderSlots();
    if (added > 0) {
      UI.showToast(`${added} gambar dimuat ke slot pengujian. Periksa label tiap slot sebelum menjalankan uji.`, "success");
    }
  });

  runAllSlotsBtn.addEventListener("click", async () => {
    const readySlots = INITIAL_SLOTS.filter((s) => Boolean(s.file));
    if (!readySlots.length) return;
    hidePtError();
    for (const slot of readySlots) {
      await runSlot(slot);
      if (slot.errorCode === "MODEL_NOT_READY") {
        break;
      }
    }
  });

  resetAllSlotsBtn.addEventListener("click", () => {
    hidePtError();
    INITIAL_SLOTS.forEach((s) => {
      if (s.previewUrl) URL.revokeObjectURL(s.previewUrl);
      s.file = null;
      s.previewUrl = null;
      s.result = null;
      s.error = null;
      s.loading = false;
      s.trueLabel = s.defaultLabel;
    });
    renderSlots();
    updateSummary();
  });

  exportReportBtn.addEventListener("click", () => {
    const tested = INITIAL_SLOTS.filter((s) => Boolean(s.result));
    if (!tested.length) return;
    const headers = [
      "Slot",
      "Label_Sebenarnya",
      "ResNet50V2_Prediksi",
      "ResNet50V2_Confidence_Persen",
      "ResNet50V2_Status",
      "MobileNetV2_Prediksi",
      "MobileNetV2_Confidence_Persen",
      "MobileNetV2_Status",
      "Catatan",
    ];
    const rows = tested.map((s) => {
      const r = s.result.predictions.ResNet50V2;
      const m = s.result.predictions.MobileNetV2;
      return [
        s.id,
        s.trueLabel,
        r.predicted_class,
        r.confidence.toFixed(2),
        s.result.evaluation.ResNet50V2_correct ? "Benar" : "Salah",
        m.predicted_class,
        m.confidence.toFixed(2),
        s.result.evaluation.MobileNetV2_correct ? "Benar" : "Salah",
        "Hasil uji coba eksternal terbatas (bukan akurasi resmi penelitian)",
      ];
    });
    const csv = [headers, ...rows]
      .map((row) => row.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(","))
      .join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "laporan_public_testing_6_gambar.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  renderSlots();
  updateSummary();
});
