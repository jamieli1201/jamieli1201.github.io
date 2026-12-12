/* ==========================================================================
   app.js — Shared theme manager, navigation active marker, and results.json
   hydration layer for the US Bank Fragility Lab.
   ========================================================================== */

(function () {
  "use strict";

  const THEME_KEY = "ubfl_theme";
  let cachedResultsPromise = null;

  function getPreferredTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {}
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
      btn.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    }
    window.dispatchEvent(new CustomEvent("ubfl:themechange", { detail: { theme } }));
  }

  function initThemeToggle() {
    applyTheme(getPreferredTheme());
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const curr = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = curr === "dark" ? "light" : "dark";
      try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
      applyTheme(next);
    });
  }

  function markActiveNav() {
    const page = (window.location.pathname.split("/").pop() || "index.html").toLowerCase();
    document.querySelectorAll(".nav-links a").forEach((a) => {
      const href = (a.getAttribute("href") || "").toLowerCase();
      if (href === page || (page === "" && href === "index.html")) {
        a.setAttribute("aria-current", "page");
      } else {
        a.removeAttribute("aria-current");
      }
    });
  }

  function loadResults() {
    if (!cachedResultsPromise) {
      cachedResultsPromise = fetch("data/results.json")
        .then((r) => {
          if (!r.ok) throw new Error("Failed to load data/results.json (" + r.status + ")");
          return r.json();
        })
        .catch((err) => {
          console.error(err);
          return null;
        });
    }
    return cachedResultsPromise;
  }

  function getByPath(obj, path) {
    if (!obj || !path) return undefined;
    return path.split(".").reduce((acc, part) => (acc && acc[part] !== undefined ? acc[part] : undefined), obj);
  }

  function formatValue(val, fmt, scale) {
    if (val === null || val === undefined || (typeof val === "number" && Number.isNaN(val))) return "—";
    if (typeof val === "string") return val;
    const num = Number(val) * (scale ? Number(scale) : 1);
    if (Number.isNaN(num)) return String(val);

    switch (fmt) {
      case "int":
        return Math.round(num).toLocaleString("en-US");
      case "dec1":
        return num.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
      case "dec2":
        return num.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      case "dec3":
        return num.toLocaleString("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
      case "pct1":
        return num.toFixed(1) + "%";
      case "pct2":
        return num.toFixed(2) + "%";
      case "signed_pct1":
        return (num > 0 ? "+" : "") + num.toFixed(1) + "%";
      case "signed_dec2":
        return (num > 0 ? "+" : "") + num.toFixed(2);
      case "signed_bps":
        return (num > 0 ? "+" : "") + Math.round(num).toLocaleString("en-US") + " bps";
      case "usd_b": {
        const sign = num < 0 ? "-" : "";
        return sign + "$" + Math.abs(num).toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "B";
      }
      case "usd_t": {
        const sign = num < 0 ? "-" : "";
        return sign + "$" + Math.abs(num).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + "T";
      }
      case "usd_m": {
        const sign = num < 0 ? "-" : "";
        return sign + "$" + Math.round(Math.abs(num)).toLocaleString("en-US") + "M";
      }
      case "ratio2":
        return num.toFixed(2) + "x";
      case "str":
      default:
        return String(val);
    }
  }

  async function hydrateResults() {
    const results = await loadResults();
    if (!results) return null;
    document.querySelectorAll("[data-result]").forEach((el) => {
      const key = el.getAttribute("data-result");
      const fmt = el.getAttribute("data-format") || "str";
      const scale = el.getAttribute("data-scale");
      const prefix = el.getAttribute("data-prefix") || "";
      const suffix = el.getAttribute("data-suffix") || "";
      const val = getByPath(results, key);
      if (val !== undefined) {
        el.textContent = prefix + formatValue(val, fmt, scale) + suffix;
      }
    });
    return results;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatAssetsCompact(assetsK) {
    if (assetsK === null || assetsK === undefined || Number.isNaN(Number(assetsK))) return "—";
    const m = Number(assetsK) / 1000;
    if (m >= 1000000) return "$" + (m / 1000000).toFixed(2) + "T";
    if (m >= 1000) return "$" + (m / 1000).toFixed(1) + "B";
    return "$" + Math.round(m).toLocaleString("en-US") + "M";
  }

  function getCssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function createTooltip() {
    let tip = document.getElementById("ubfl-tooltip");
    if (!tip) {
      tip = document.createElement("div");
      tip.id = "ubfl-tooltip";
      tip.className = "chart-tooltip";
      document.body.appendChild(tip);
    }
    return {
      show(html, event) {
        tip.innerHTML = html;
        tip.style.display = "block";
        const pad = 14;
        const x = Math.min(window.innerWidth - tip.offsetWidth - pad, event.clientX + pad);
        const y = Math.min(window.innerHeight - tip.offsetHeight - pad, event.clientY + pad);
        tip.style.left = Math.max(8, x) + "px";
        tip.style.top = Math.max(8, y) + "px";
      },
      hide() {
        tip.style.display = "none";
      },
    };
  }

  window.UBFL = {
    loadResults,
    hydrateResults,
    formatValue,
    formatAssetsCompact,
    escapeHtml,
    getCssVar,
    createTooltip,
  };

  document.addEventListener("DOMContentLoaded", () => {
    initThemeToggle();
    markActiveNav();
    hydrateResults();
  });
})();
