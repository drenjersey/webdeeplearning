/* ==========================================================================
   Durian Checker — Static Sampling & Google Colab Evaluation Plots
   Menampilkan kurva Accuracy/Loss, Confusion Matrix (Matplotlib style),
   dan grafik metrik jika tersedia di config/ (bukan angka dummy).
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  const UI = window.DurianUI;
  const evalData = window.COLAB_EVAL_DATA;
  const colabImages = window.COLAB_IMAGES || {};

  function placeholderBox(title, expectedFile, detail) {
    return `
      <div class="colab-empty">
        <strong style="color:var(--text);">${UI.escapeHtml(title)}</strong>
        <div>${UI.escapeHtml(detail)}</div>
        <div>Taruh file <code>static/images/colab/${UI.escapeHtml(expectedFile)}</code></div>
      </div>
    `;
  }

  function renderColabCurve(wrapId, modelName, modelData, expectedPng) {
    const wrap = document.getElementById(wrapId);
    if (!wrap) return;
    const h = (modelData && modelData.history) || {};
    const epochs = h.epochs || [];
    const hasAcc = (h.train_accuracy || []).length > 0 || (h.val_accuracy || []).length > 0;
    const hasLoss = (h.train_loss || []).length > 0 || (h.val_loss || []).length > 0;

    if (!epochs.length || (!hasAcc && !hasLoss)) {
      wrap.innerHTML = placeholderBox(
        `${modelName} — Kurva Accuracy & Loss`,
        expectedPng,
        "Atau taruh file CSV history dari Google Colab di config/evaluation_data/."
      );
      return;
    }

    if (typeof window.Chart === "undefined") {
      wrap.innerHTML = placeholderBox(
        `${modelName} — Chart.js tidak tersedia`,
        expectedPng,
        "Mode offline: gunakan gambar PNG hasil Colab atau sambungkan internet."
      );
      return;
    }

    wrap.innerHTML = `
      <div class="colab-figure">
        <div class="colab-figure-title">${UI.escapeHtml(modelName)} — Training &amp; Validation Accuracy / Loss</div>
        <div style="display:grid;gap:14px;">
          <div>
            <div style="font-size:11.5px;font-weight:600;color:#111827;text-align:center;margin-bottom:4px;">Model Accuracy</div>
            <div style="position:relative;height:185px;"><canvas id="${wrapId}_acc"></canvas></div>
          </div>
          <div>
            <div style="font-size:11.5px;font-weight:600;color:#111827;text-align:center;margin-bottom:4px;">Model Loss</div>
            <div style="position:relative;height:185px;"><canvas id="${wrapId}_loss"></canvas></div>
          </div>
        </div>
      </div>
    `;

    UI.applyChartDefaults();
    const labels = epochs.map((e) => String(e));

    if (hasAcc) {
      new Chart(document.getElementById(`${wrapId}_acc`), {
        type: "line",
        data: {
          labels,
          datasets: [
            {
              label: "train",
              data: h.train_accuracy || [],
              borderColor: "#1f77b4",
              backgroundColor: "#1f77b4",
              borderWidth: 2,
              tension: 0,
              pointRadius: epochs.length > 30 ? 0 : 2,
              fill: false,
            },
            {
              label: "val",
              data: h.val_accuracy || [],
              borderColor: "#ff7f0e",
              backgroundColor: "#ff7f0e",
              borderWidth: 2,
              tension: 0,
              pointRadius: epochs.length > 30 ? 0 : 2,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: "top", align: "end", labels: { boxWidth: 14, color: "#111827" } },
          },
          scales: {
            x: { title: { display: true, text: "Epoch", color: "#111827" }, ticks: { color: "#374151" }, grid: { color: "#e5e7eb" } },
            y: { min: 0, max: 100, title: { display: true, text: "Accuracy (%)", color: "#111827" }, ticks: { color: "#374151" }, grid: { color: "#e5e7eb" } },
          },
        },
      });
    }

    if (hasLoss) {
      new Chart(document.getElementById(`${wrapId}_loss`), {
        type: "line",
        data: {
          labels,
          datasets: [
            {
              label: "train",
              data: h.train_loss || [],
              borderColor: "#1f77b4",
              backgroundColor: "#1f77b4",
              borderWidth: 2,
              tension: 0,
              pointRadius: epochs.length > 30 ? 0 : 2,
              fill: false,
            },
            {
              label: "val",
              data: h.val_loss || [],
              borderColor: "#ff7f0e",
              backgroundColor: "#ff7f0e",
              borderWidth: 2,
              tension: 0,
              pointRadius: epochs.length > 30 ? 0 : 2,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: "top", align: "end", labels: { boxWidth: 14, color: "#111827" } },
          },
          scales: {
            x: { title: { display: true, text: "Epoch", color: "#111827" }, ticks: { color: "#374151" }, grid: { color: "#e5e7eb" } },
            y: { beginAtZero: true, title: { display: true, text: "Loss", color: "#111827" }, ticks: { color: "#374151" }, grid: { color: "#e5e7eb" } },
          },
        },
      });
    }
  }

  function renderConfusionMatrix(wrapId, modelName, matrix, classNames, expectedPng) {
    const wrap = document.getElementById(wrapId);
    if (!wrap) return;
    if (!Array.isArray(matrix) || !matrix.length) {
      wrap.innerHTML = placeholderBox(
        `Confusion Matrix — ${modelName}`,
        expectedPng,
        "Atau isi confusion_matrix pada config/model_metrics.json / CSV."
      );
      return;
    }

    const size = matrix.length;
    const labels =
      classNames && classNames.length === size
        ? classNames
        : Array.from({ length: size }, (_, i) => `Kelas ${i}`);

    let maxVal = 1;
    matrix.forEach((row) =>
      row.forEach((v) => {
        if (v > maxVal) maxVal = v;
      })
    );

    const grid = document.createElement("div");
    grid.className = "cm-mpl";
    grid.style.gridTemplateColumns = `104px repeat(${size}, minmax(60px, 1fr))`;
    grid.style.minWidth = `${104 + size * 64}px`;

    const corner = document.createElement("div");
    corner.className = "cm-mpl-head";
    corner.style.fontSize = "10px";
    corner.style.color = "#6b7280";
    corner.textContent = "True \\ Pred";
    grid.appendChild(corner);

    labels.forEach((lbl) => {
      const h = document.createElement("div");
      h.className = "cm-mpl-head";
      h.textContent = lbl;
      grid.appendChild(h);
    });

    matrix.forEach((row, rIdx) => {
      const rHead = document.createElement("div");
      rHead.className = "cm-mpl-head";
      rHead.style.justifyContent = "flex-end";
      rHead.style.paddingRight = "8px";
      rHead.textContent = labels[rIdx];
      grid.appendChild(rHead);

      row.forEach((val) => {
        const cell = document.createElement("div");
        cell.className = "cm-mpl-cell";
        // Palet Greens klasik ala matplotlib cmap='Greens'
        const t = Math.max(0, Math.min(1, val / maxVal));
        const r = Math.round(247 - t * (247 - 0));
        const g = Math.round(252 - t * (252 - 109));
        const b = Math.round(245 - t * (245 - 44));
        cell.style.background = `rgb(${r}, ${g}, ${b})`;
        cell.style.color = t > 0.52 ? "#ffffff" : "#111827";
        cell.textContent = val;
        grid.appendChild(cell);
      });
    });

    const fig = document.createElement("div");
    fig.className = "colab-figure";
    fig.innerHTML = `<div class="colab-figure-title">Confusion Matrix — ${UI.escapeHtml(modelName)}</div>`;
    const scroll = document.createElement("div");
    scroll.className = "table-wrap";
    scroll.appendChild(grid);
    fig.appendChild(scroll);
    wrap.innerHTML = "";
    wrap.appendChild(fig);
  }

  function renderMetricsBar(wrapId, data) {
    const wrap = document.getElementById(wrapId);
    if (!wrap) return;
    const r = (data && data.models && data.models.ResNet50V2) || {};
    const m = (data && data.models && data.models.MobileNetV2) || {};
    const valsR = [r.accuracy, r.precision, r.recall, r.f1_score];
    const valsM = [m.accuracy, m.precision, m.recall, m.f1_score];
    if (valsR.every((v) => v === null || v === undefined) && valsM.every((v) => v === null || v === undefined)) {
      wrap.innerHTML = placeholderBox(
        "Grafik Perbandingan Metrik",
        "comparison_chart.png",
        "Atau isi metrik aktual di config/model_metrics.json / CSV."
      );
      return;
    }

    if (typeof window.Chart === "undefined") {
      wrap.innerHTML = placeholderBox(
        "Grafik Perbandingan Metrik",
        "comparison_chart.png",
        "Chart.js tidak tersedia (mode offline)."
      );
      return;
    }

    wrap.innerHTML = `
      <div class="colab-figure">
        <div class="colab-figure-title">Perbandingan Metrik Testing (%)</div>
        <div class="chart-box"><canvas id="colabMetricsCanvas"></canvas></div>
      </div>
    `;
    UI.applyChartDefaults();
    new Chart(document.getElementById("colabMetricsCanvas"), {
      type: "bar",
      data: {
        labels: ["Accuracy", "Precision", "Recall", "F1-Score"],
        datasets: [
          {
            label: "ResNet50V2",
            data: valsR.map((v) => v ?? 0),
            backgroundColor: "#1e8e4c",
            borderColor: "#14532d",
            borderWidth: 1,
          },
          {
            label: "MobileNetV2",
            data: valsM.map((v) => v ?? 0),
            backgroundColor: "#6c8f80",
            borderColor: "#465e53",
            borderWidth: 1,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { color: "#111827" } },
          tooltip: {
            callbacks: {
              label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)}%`,
            },
          },
        },
        scales: {
          y: { min: 0, max: 100, ticks: { color: "#374151", callback: (v) => `${v}%` }, grid: { color: "#e5e7eb" } },
          x: { ticks: { color: "#111827" }, grid: { display: false } },
        },
      },
    });
  }

  if (evalData && evalData.models) {
    if (!colabImages.resnet50v2_curve) {
      renderColabCurve("resnetCurveWrap", "ResNet50V2", evalData.models.ResNet50V2, "resnet50v2_curve.png");
    }
    if (!colabImages.mobilenetv2_curve) {
      renderColabCurve("mobilenetCurveWrap", "MobileNetV2", evalData.models.MobileNetV2, "mobilenetv2_curve.png");
    }
    if (!colabImages.resnet50v2_cm) {
      renderConfusionMatrix("cmResnetWrap", "ResNet50V2", evalData.models.ResNet50V2.confusion_matrix, evalData.class_names, "resnet50v2_cm.png");
    }
    if (!colabImages.mobilenetv2_cm) {
      renderConfusionMatrix("cmMobilenetWrap", "MobileNetV2", evalData.models.MobileNetV2.confusion_matrix, evalData.class_names, "mobilenetv2_cm.png");
    }
    if (!colabImages.comparison_chart) {
      renderMetricsBar("metricsBarWrap", evalData);
    }
  }
});
