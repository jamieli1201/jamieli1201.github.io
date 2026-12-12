/* Downloads page: Cleaned Dataset Cards + Searchable Data Dictionary */
(function () {
  const DESCRIPTIONS = {
    "harmony_works_summary.csv": "Work-level functional harmony summary across 1,283 When-in-Rome analyses (entropy, chromaticism, sevenths, modulations, root motion, key-normalized PC profile).",
    "harmony_works_summary.json": "JSON records version of harmony_works_summary.csv for web or Python reuse.",
    "voice_leading_scores_summary.csv": "Polyphonic counterpoint & voice-leading summary across 1,956 music21 and OpenScore PD scores (contrary/oblique/similar/parallel motion, ∥5ths/∥8ves, L1, dissonance).",
    "voice_leading_scores_summary.json": "JSON records version of voice_leading_scores_summary.csv.",
    "era_harmony_summary.csv": "Era-aggregated functional harmony metrics with medians and 1,000-resample 95% bootstrap confidence intervals.",
    "era_voice_leading_summary.csv": "Era-aggregated counterpoint metrics with medians and 1,000-resample 95% bootstrap confidence intervals.",
    "chord_transitions_by_era.csv": "Directed canonical chord-to-chord transition counts and conditional probabilities P(target | source) across eras.",
  };

  function renderDatasets(results) {
    const grid = document.getElementById("dataset-cards-grid");
    if (!grid || !results.datasets) return;
    grid.innerHTML = results.datasets
      .map((d) => {
        const ext = d.filename.split(".").pop().toUpperCase();
        return `<article class="card">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
            <span class="badge ${ext === "CSV" ? "badge-teal" : "badge-ochre"}">${ext}</span>
            <span class="mono small muted">${d.size_kb} KB</span>
          </div>
          <h3 style="margin-top:0.6rem; font-size:1.05rem; word-break:break-word;"><code>${d.filename}</code></h3>
          <p class="small muted">${DESCRIPTIONS[d.filename] || "Cleaned dataset exported by code/export_web.py."}</p>
          <a class="btn btn-sm btn-primary" href="${d.path}" download>Download ${ext}</a>
        </article>`;
      })
      .join("");
  }

  function renderDictionary(dictRows) {
    const tbody = document.getElementById("dict-tbody");
    const filterEl = document.getElementById("dict-filter");
    const dsEl = document.getElementById("dict-dataset");
    if (!tbody) return;

    function draw() {
      const q = (filterEl?.value || "").trim().toLowerCase();
      const ds = dsEl?.value || "ALL";
      const filtered = dictRows.filter((r) => {
        if (ds !== "ALL" && r.dataset !== ds) return false;
        if (q && !(r.column.toLowerCase().includes(q) || r.description.toLowerCase().includes(q))) return false;
        return true;
      });
      tbody.innerHTML = filtered
        .map(
          (r) => `<tr>
            <td><code>${r.dataset}</code></td>
            <td><strong><code>${r.column}</code></strong></td>
            <td class="mono small">${r.type}</td>
            <td class="small muted">${r.unit}</td>
            <td class="small">${r.description}</td>
          </tr>`
        )
        .join("");
    }

    filterEl?.addEventListener("input", draw);
    dsEl?.addEventListener("change", draw);
    draw();
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const res = window.LabResults || (await window.CantusLab.hydrateResults());
    if (res) renderDatasets(res);
    try {
      const dictRows = await window.CantusLab.loadJSON("data/data_dictionary.json");
      renderDictionary(dictRows);
    } catch (e) {
      console.error("Failed to load data dictionary:", e);
    }
  });
})();
