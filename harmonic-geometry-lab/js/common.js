/* Shared utilities, theme management, navigation, and results.json hydrator */
(function () {
  const THEME_KEY = "cantus_theme_v1";

  function applyTheme(theme) {
    const root = document.documentElement;
    if (theme === "dark") {
      root.setAttribute("data-theme", "dark");
    } else {
      root.removeAttribute("data-theme");
    }
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
      btn.textContent = theme === "dark" ? "Light paper" : "Dark hall";
    }
  }

  function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem(THEME_KEY); } catch (_) {}
    if (!saved && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      saved = "dark";
    }
    applyTheme(saved || "light");
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
        const next = current === "dark" ? "light" : "dark";
        applyTheme(next);
        try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
        window.dispatchEvent(new CustomEvent("themechange", { detail: { theme: next } }));
      });
    }
  }

  function initNav() {
    const toggle = document.getElementById("nav-toggle");
    const links = document.getElementById("nav-links");
    if (toggle && links) {
      toggle.addEventListener("click", () => {
        const open = links.classList.toggle("open");
        toggle.setAttribute("aria-expanded", open ? "true" : "false");
      });
    }
    const file = window.location.pathname.split("/").pop() || "index.html";
    document.querySelectorAll(".nav-links a").forEach((a) => {
      const href = a.getAttribute("href");
      if (href === file) {
        a.setAttribute("aria-current", "page");
      }
    });
  }

  const jsonCache = new Map();
  async function loadJSON(relPath) {
    if (jsonCache.has(relPath)) return jsonCache.get(relPath);
    const resp = await fetch(relPath);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${relPath}`);
    const data = await resp.json();
    jsonCache.set(relPath, data);
    return data;
  }

  function resolvePath(obj, dotPath) {
    return dotPath.split(".").reduce((acc, k) => (acc && acc[k] !== undefined ? acc[k] : undefined), obj);
  }

  function formatValue(val, fmt) {
    if (val === undefined || val === null) return "—";
    if (typeof val === "string") return val;
    if (typeof val !== "number") return String(val);
    switch (fmt) {
      case "int":
        return Math.round(val).toLocaleString("en-US");
      case "dec1":
        return val.toFixed(1);
      case "dec2":
        return val.toFixed(2);
      case "dec3":
        return val.toFixed(3);
      case "pct1":
        return `${(val * 100).toFixed(1)}%`;
      case "pct":
        return `${val.toFixed(1)}%`;
      case "pval":
        if (val < 1e-4) return "< 1e-4";
        return val.toExponential(2);
      default:
        return Number.isInteger(val) ? val.toLocaleString("en-US") : val.toFixed(2);
    }
  }

  async function hydrateResults() {
    try {
      const results = await loadJSON("data/results.json");
      document.querySelectorAll("[data-result]").forEach((el) => {
        const key = el.getAttribute("data-result");
        const fmt = el.getAttribute("data-format");
        const val = resolvePath(results, key);
        if (val !== undefined) {
          el.textContent = formatValue(val, fmt);
        }
      });
      window.LabResults = results;
      window.dispatchEvent(new CustomEvent("resultsready", { detail: results }));
      return results;
    } catch (err) {
      console.error("Failed to load data/results.json:", err);
      return null;
    }
  }

  window.CantusLab = {
    loadJSON,
    formatValue,
    hydrateResults,
    ERA_COLORS: {
      "Medieval/Renaissance": "#9c6a1f",
      Baroque: "#1e5f74",
      Classical: "#b84a27",
      Romantic: "#6b3fa0",
      "Early Modern": "#2a7b5b",
    },
  };

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initNav();
    hydrateResults();
  });
})();
