/* Models page: Sequence Benchmarks, Cross-Era Transfer, Grouped Style Attribution & Confusion Matrix */
(function () {
  function renderSequenceSection(seq) {
    const tbody = document.getElementById("seq-models-tbody");
    if (tbody) {
      tbody.innerHTML = seq.models
        .map((m) => {
          const isBest = m.cross_entropy_bits === Math.min(...seq.models.map((x) => x.cross_entropy_bits));
          return `<tr ${isBest ? 'style="background:var(--color-accent-soft);"' : ""}>
            <td><strong>${m.model}</strong></td>
            <td><span class="badge">${m.family}</span></td>
            <td class="num">${m.cross_entropy_bits.toFixed(3)}</td>
            <td class="num">${m.perplexity.toFixed(2)}</td>
            <td class="num">${(m.top1_acc * 100).toFixed(1)}%</td>
            <td class="num">${(m.top3_acc * 100).toFixed(1)}%</td>
          </tr>`;
        })
        .join("");
    }

    // Cross-era transfer heatmap
    const matWrap = document.getElementById("cross-era-matrix");
    if (matWrap && seq.cross_era_transfer_bits?.length) {
      const eras = seq.cross_era_transfer_bits.map((r) => r.train_era);
      let html = `<table><thead><tr><th>Train Era \\ Test Era</th>${eras.map((e) => `<th class="num">${e.replace("Medieval/", "")}</th>`).join("")}</tr></thead><tbody>`;
      seq.cross_era_transfer_bits.forEach((r) => {
        html += `<tr><td><strong>${r.train_era}</strong></td>`;
        eras.forEach((te) => {
          const val = r.scores[te];
          const isDiag = r.train_era === te;
          html += `<td class="num" ${isDiag ? 'style="font-weight:700; background:var(--color-teal-soft);"' : ""}>${val !== undefined ? val.toFixed(2) + " b" : "—"}</td>`;
        });
        html += "</tr>";
      });
      html += "</tbody></table>";
      matWrap.innerHTML = html;
    }
  }

  function renderAttributionExplorer(modelsData) {
    const taskSel = document.getElementById("attr-task-sel");
    const modelSel = document.getElementById("attr-model-sel");
    const tbody = document.getElementById("attr-models-tbody");
    const cmWrap = document.getElementById("attr-cm-wrap");
    const fiWrap = document.getElementById("attr-fi-wrap");
    if (!taskSel || !tbody) return;

    const TASK_MAP = {
      era_harmonic: modelsData.era_harmonic_attribution,
      composer_harmonic: modelsData.composer_harmonic_attribution,
      era_vl: modelsData.era_voice_leading_attribution,
    };

    function updateModelsDropdown(taskObj) {
      modelSel.innerHTML = taskObj.models
        .map((m, idx) => `<option value="${idx}" ${idx === 2 ? "selected" : ""}>${m.model}</option>`)
        .join("");
    }

    function drawConfusion(taskObj, mIdx) {
      const m = taskObj.models[mIdx] || taskObj.models[0];
      const classes = taskObj.classes;
      const cm = m.confusion_matrix;
      if (!cm || !cmWrap) return;

      let html = `<table><thead><tr><th>True \\ Predicted</th>${classes
        .map((c) => `<th class="num">${c.split(" ").slice(-1)[0].slice(0, 10)}</th>`)
        .join("")}</tr></thead><tbody>`;
      cm.forEach((row, rIdx) => {
        const rowSum = row.reduce((a, b) => a + b, 0) || 1;
        html += `<tr><td><strong>${classes[rIdx]}</strong></td>`;
        row.forEach((val, cIdx) => {
          const pct = (val / rowSum) * 100;
          const bg = rIdx === cIdx ? `rgba(30, 95, 116, ${(0.12 + 0.55 * (val / rowSum)).toFixed(2)})` : val > 0 ? `rgba(184, 74, 39, ${(0.04 + 0.32 * (val / rowSum)).toFixed(2)})` : "transparent";
          html += `<td class="num" style="background:${bg};" title="${val} works (${pct.toFixed(1)}%)">${val}</td>`;
        });
        html += "</tr>";
      });
      html += "</tbody></table>";
      cmWrap.innerHTML = html;
    }

    function drawFeatureImportance(taskObj) {
      if (!fiWrap || !taskObj.feature_importance) return;
      const items = taskObj.feature_importance.slice(0, 10);
      const maxImp = Math.max(...items.map((x) => x.importance), 0.01);
      fiWrap.innerHTML = items
        .map((it) => {
          const w = Math.max(2, (it.importance / maxImp) * 100);
          return `<div style="margin-bottom:0.45rem;">
            <div style="display:flex; justify-content:space-between; font-size:0.8rem;">
              <code>${it.feature}</code>
              <span class="mono">+${(it.importance * 100).toFixed(2)} pts</span>
            </div>
            <div style="height:7px; background:var(--color-surface-alt); border-radius:4px; overflow:hidden; margin-top:2px;">
              <div style="width:${w.toFixed(1)}%; height:100%; background:var(--color-teal);"></div>
            </div>
          </div>`;
        })
        .join("");
    }

    function renderTask() {
      const taskObj = TASK_MAP[taskSel.value];
      if (!taskObj) return;
      const bestBacc = Math.max(...taskObj.models.map((m) => m.balanced_accuracy));
      tbody.innerHTML = taskObj.models
        .map((m) => {
          const isBest = m.balanced_accuracy === bestBacc;
          return `<tr ${isBest ? 'style="background:var(--color-teal-soft);"' : ""}>
            <td><strong>${m.model}</strong></td>
            <td><span class="badge">${m.family}</span></td>
            <td class="num">${(m.accuracy * 100).toFixed(1)}%</td>
            <td class="num"><strong>${(m.balanced_accuracy * 100).toFixed(1)}%</strong></td>
            <td class="num">${(m.macro_f1 * 100).toFixed(1)}%</td>
            <td class="num">${(m.top2_accuracy * 100).toFixed(1)}%</td>
          </tr>`;
        })
        .join("");
      updateModelsDropdown(taskObj);
      drawConfusion(taskObj, parseInt(modelSel.value, 10) || 0);
      drawFeatureImportance(taskObj);
    }

    taskSel.addEventListener("change", renderTask);
    modelSel.addEventListener("change", () => {
      drawConfusion(TASK_MAP[taskSel.value], parseInt(modelSel.value, 10) || 0);
    });
    renderTask();
  }

  function renderNetworkTable(theory) {
    const tbody = document.getElementById("net-summary-tbody");
    if (!tbody || !theory?.network_summaries) return;
    const order = ["Medieval/Renaissance", "Baroque", "Classical", "Romantic", "Early Modern", "All Eras"];
    tbody.innerHTML = order
      .filter((e) => theory.network_summaries[e])
      .map((era) => {
        const n = theory.network_summaries[era];
        const top3 = n.top_pagerank.slice(0, 3).map((p) => `${p.chord} (${p.score.toFixed(2)})`).join(", ");
        return `<tr>
          <td><strong>${era}</strong></td>
          <td class="num">${n.nodes}</td>
          <td class="num">${n.edges}</td>
          <td class="num">${n.density.toFixed(3)}</td>
          <td class="num">${n.weighted_reciprocity.toFixed(3)}</td>
          <td class="num">${n.weighted_clustering.toFixed(3)}</td>
          <td class="small mono">${top3}</td>
        </tr>`;
      })
      .join("");
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const res = window.LabResults || (await window.CantusLab.hydrateResults());
    if (!res) return;
    renderSequenceSection(res.models.sequence_modeling);
    renderAttributionExplorer(res.models);
    renderNetworkTable(res.theory);
  });
})();
