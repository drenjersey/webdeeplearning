/* ==========================================================================
   Durian Checker — Shared Frontend Utilities
   ========================================================================== */

window.DurianUI = (function () {
  const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"];
  const MAX_BYTES = (window.DURIAN_CONFIG && window.DURIAN_CONFIG.maxFileSizeBytes) || 10 * 1024 * 1024;

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function validateImageFile(file) {
    if (!file) {
      return { valid: false, message: "Tidak ada file yang dipilih." };
    }
    const name = file.name || "";
    const ext = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      return {
        valid: false,
        message: `Format file '.${ext || "unknown"}' tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP.`,
      };
    }
    if (file.size <= 0) {
      return { valid: false, message: "File gambar kosong atau tidak dapat dibaca." };
    }
    if (file.size > MAX_BYTES) {
      return {
        valid: false,
        message: `Ukuran file (${formatBytes(file.size)}) melebihi batas maksimum 10 MB.`,
      };
    }
    return { valid: true };
  }

  function showToast(message, type = "info", durationMs = 4000) {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = String(message ?? "");
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.2s ease";
      setTimeout(() => toast.remove(), 220);
    }, durationMs);
  }

  function applyChartDefaults() {
    if (typeof window.Chart === "undefined") return;
    // Gaya plot putih ala Matplotlib / Google Colab
    Chart.defaults.color = "#374151";
    Chart.defaults.borderColor = "#e5e7eb";
    Chart.defaults.font.family = "'DejaVu Sans', 'Inter', system-ui, sans-serif";
    Chart.defaults.font.size = 11.5;
  }

  function initMenu() {
    const btn = document.getElementById("menuToggle");
    const nav = document.getElementById("navLinks");
    if (!btn || !nav) return;
    btn.addEventListener("click", () => {
      nav.classList.toggle("open");
    });
    nav.querySelectorAll(".nav-link").forEach((link) => {
      link.addEventListener("click", () => {
        nav.classList.remove("open");
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMenu();
    applyChartDefaults();
  });

  return {
    escapeHtml,
    formatBytes,
    validateImageFile,
    showToast,
    applyChartDefaults,
  };
})();
