/* ==========================================================================
   model.js — Live counterfactual balance-sheet stress simulator across all active
   U.S. banks + interactive walk-forward ML benchmark & feature importance charts.
   ========================================================================== */

(function () {
  "use strict";

  let allBanks = [];
  let modelEval = null;
  let mlView = "wf";
  let impEra = "tight";
  let tip = null;

  function runSimulation() {
    if (!allBanks.length) return;
    const drBps = Number(document.getElementById("sim-dr").value);
    const runPct = Number(document.getElementById("sim-run").value);
    const hairPct = Number(document.getElementById("sim-hair").value);
    const minAstM = Number(document.getElementById("sim-min-assets").value || 0);

    document.getElementById("lbl-sim-dr").textContent = (drBps > 0 ? "+" : "") + drBps + " bps";
    document.getElementById("lbl-sim-run").textContent = runPct + "%";
    document.getElementById("lbl-sim-hair").textContent = hairPct + "%";

    const dr = drBps / 10000;
    const runoff = runPct / 100;
    const haircut = hairPct / 100;

    const scope = allBanks.filter(b => (b.asset_k || 0) >= minAstM * 1000);
    let totUnrealK = 0;
    let nCap = 0, astCapK = 0;
    let nLiq = 0, astLiqK = 0;
    let nDual = 0, astDualK = 0;

    const rows = [];
    for (const b of scope) {
      const astK = b.asset_k || 1;
      const scMv = b.scmv_k != null ? b.scmv_k : (b.sc_k || 0);
      const pledged = Math.max(b.pledged_k || 0, 0);
      const dur = b.dur || 3.8;
      const rbct1 = b.rbct1_k != null ? b.rbct1_k : (b.eq_k || 0);
      const baseUnr = b.tot_unr_k || 0;
      const dSecMv = -dur * dr * scMv;

      const stressedUnreal = baseUnr + dSecMv;
      totUnrealK += stressedUnreal;

      const stressedScMv = Math.max(scMv + dSecMv, 0);
      const stressedUnencumb = Math.max(stressedScMv - pledged, 0);
      const stressedLev = 100 * (rbct1 + stressedUnreal) / astK;

      const liqAvail = (b.cash_k || 0) + (1 - haircut) * stressedUnencumb;
      const uninsK = b.unins_k || 0;
      const runNeed = runoff * uninsK;
      const shortfallK = Math.max(runNeed - liqAvail, 0);
      const covRatio = runNeed > 0 ? liqAvail / runNeed : null;

      const capFail = stressedLev < 5.0;
      const liqFail = uninsK > 0 && shortfallK > 0;
      if (capFail) { nCap++; astCapK += astK; }
      if (liqFail) { nLiq++; astLiqK += astK; }
      if (capFail && liqFail) { nDual++; astDualK += astK; }

      rows.push({
        cert: b.cert,
        name: b.name,
        st: b.st,
        asset_k: astK,
        base_mtm: b.mtm_t1_lev,
        stressed_lev: stressedLev,
        cov_ratio: covRatio,
        shortfall_m: shortfallK / 1000,
      });
    }

    const unrB = totUnrealK / 1e6;
    document.getElementById("sim-kpi-unreal").textContent = (unrB < 0 ? "-" : "") + "$" + Math.abs(unrB).toFixed(1) + "B";
    document.getElementById("sim-kpi-unreal-sub").textContent = `${scope.length.toLocaleString()} banks in selected scope`;
    document.getElementById("sim-kpi-cap").textContent = nCap.toLocaleString();
    document.getElementById("sim-kpi-cap-sub").textContent = `$${(astCapK / 1e6).toFixed(1)}B combined assets`;
    document.getElementById("sim-kpi-liq").textContent = nLiq.toLocaleString();
    document.getElementById("sim-kpi-liq-sub").textContent = `$${(astLiqK / 1e6).toFixed(1)}B combined assets`;
    document.getElementById("sim-kpi-dual").textContent = nDual.toLocaleString();
    document.getElementById("sim-kpi-dual-sub").textContent = `$${(astDualK / 1e6).toFixed(1)}B combined assets`;

    rows.sort((a, b) => {
      if (runoff > 0 && Math.abs(b.shortfall_m - a.shortfall_m) > 0.01) {
        return b.shortfall_m - a.shortfall_m;
      }
      return a.stressed_lev - b.stressed_lev;
    });

    const tbody = document.getElementById("sim-top-tbody");
    tbody.innerHTML = rows.slice(0, 15).map(r => `
      <tr>
        <td><strong>${window.UBFL.escapeHtml(r.name)}</strong> (${window.UBFL.escapeHtml(r.st || "")})</td>
        <td class="num tabular">${window.UBFL.formatAssetsCompact(r.asset_k)}</td>
        <td class="num tabular">${r.base_mtm == null ? "—" : r.base_mtm.toFixed(2) + "%"}</td>
        <td class="num tabular" style="color:${r.stressed_lev < 5 ? "var(--status-danger)" : "inherit"}; font-weight:${r.stressed_lev < 5 ? 700 : 400};">${r.stressed_lev.toFixed(2)}%</td>
        <td class="num tabular">${r.cov_ratio == null ? "—" : r.cov_ratio.toFixed(2) + "x"}</td>
        <td class="num tabular" style="color:${r.shortfall_m > 0 ? "var(--status-warning)" : "inherit"};">$${Math.round(r.shortfall_m).toLocaleString()}M</td>
      </tr>
    `).join("");
  }

  function renderBenchmarkTable() {
    if (!modelEval || !modelEval.ml) return;
    const ml = modelEval.ml;
    const names = [
      "CAMELS Logit (Baseline)",
      "Structural Interaction Logit",
      "HistGradientBoosting",
      "Random Forest",
    ];
    const fmt = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));
    const fmtPct = (v) => (v == null ? "—" : (Number(v) * 100).toFixed(1) + "%");
    document.getElementById("ml-bench-tbody").innerHTML = names.map(name => {
      const wf = ml.walk_forward_overall[name] || {};
      const gfc = ml.regime_pre2007_to_gfc[name] || {};
      const tf = ml.regime_pre2021_to_tightening_fail[name] || {};
      const ts = ml.regime_pre2021_to_tightening_stress[name] || {};
      return `
        <tr>
          <td><strong>${window.UBFL.escapeHtml(name)}</strong></td>
          <td class="num tabular">${fmt(wf.auroc)}</td>
          <td class="num tabular">${fmt(wf.auprc)}</td>
          <td class="num tabular">${fmtPct(wf.recall_top5pct)}</td>
          <td class="num tabular">${wf.lift_top5pct == null ? "—" : wf.lift_top5pct.toFixed(1) + "x"}</td>
          <td class="num tabular">${fmt(gfc.auroc)}</td>
          <td class="num tabular">${fmt(tf.auroc)}</td>
          <td class="num tabular">${fmt(ts.auroc)}</td>
        </tr>
      `;
    }).join("");

    // Pre-computed scenarios
    const scens = modelEval.stress_scenarios || [];
    document.getElementById("precomp-scen-tbody").innerHTML = scens.map(s => `
      <tr>
        <td>${window.UBFL.escapeHtml(s.scenario)}</td>
        <td class="num tabular">${s.n_cap_below_5pct.toLocaleString()}</td>
        <td class="num tabular">${s.n_liq_shortfall.toLocaleString()}</td>
        <td class="num tabular">${s.n_dual_fragile.toLocaleString()}</td>
        <td class="num tabular">$${Number(s.assets_dual_fragile_b).toLocaleString()}B</td>
      </tr>
    `).join("");

    // Historical OOS failed bank cases
    const cases = ml.oos_failed_bank_cases || [];
    document.getElementById("oos-cases-tbody").innerHTML = cases.map(c => `
      <tr>
        <td><strong>${window.UBFL.escapeHtml(c.name)}</strong><br><span class="xs muted">CERT ${c.cert}</span></td>
        <td class="tabular">${window.UBFL.escapeHtml(c.fail_date || "—")}</td>
        <td class="tabular">${window.UBFL.escapeHtml(c.last_quarter)}</td>
        <td class="num tabular">$${c.assets_b.toFixed(2)}B</td>
        <td class="num tabular">${c.unins_share_dom == null ? "—" : c.unins_share_dom.toFixed(1) + "%"}</td>
        <td class="num tabular">${c.total_unreal_eq_pct == null ? "—" : c.total_unreal_eq_pct.toFixed(1) + "%"}</td>
        <td class="num tabular">${c.t1_lev == null ? "—" : c.t1_lev.toFixed(2) + "%"}</td>
        <td class="num tabular">${c.ncl_ratio == null ? "—" : c.ncl_ratio.toFixed(2) + "%"}</td>
        <td class="num tabular"><span class="badge ${c.oos_hgbm_percentile >= 90 ? "badge-danger" : "badge-warning"}">${c.oos_hgbm_percentile.toFixed(1)}</span></td>
        <td class="num tabular">${c.oos_camels_percentile.toFixed(1)}</td>
      </tr>
    `).join("");
  }

  function renderMlPerfChart() {
    const box = document.getElementById("ml-perf-chart");
    if (!box || !modelEval || !window.d3) return;
    box.innerHTML = "";

    const w = Math.max(300, box.clientWidth || 520);
    const h = 330;
    const m = { top: 20, right: 20, bottom: 52, left: 48 };
    const svg = d3.select(box).append("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("role", "img");

    const cGrid = window.UBFL.getCssVar("--chart-grid");
    const cAxis = window.UBFL.getCssVar("--chart-axis");
    const palette = {
      "CAMELS Logit (Baseline)": window.UBFL.getCssVar("--chart-axis"),
      "Structural Interaction Logit": window.UBFL.getCssVar("--chart-teal"),
      "HistGradientBoosting": window.UBFL.getCssVar("--chart-blue"),
      "Random Forest": window.UBFL.getCssVar("--chart-amber"),
    };

    if (mlView === "wf") {
      const periods = modelEval.ml.walk_forward_by_period || [];
      const x = d3.scalePoint().domain(periods.map(p => p.period)).range([m.left, w - m.right]).padding(0.4);
      const y = d3.scaleLinear().domain([0.55, 1.0]).range([h - m.bottom, m.top]);
      svg.append("g").attr("transform", `translate(0,${h - m.bottom})`)
        .call(d3.axisBottom(x)).selectAll("text").attr("transform", "rotate(-22)").style("text-anchor", "end");
      svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).ticks(5))
        .call(g => g.selectAll(".tick line").clone().attr("x2", w - m.left - m.right).attr("stroke", cGrid).attr("stroke-dasharray", "3,3"))
        .attr("color", cAxis);

      Object.entries(palette).forEach(([name, col]) => {
        const line = d3.line().defined(d => d[name] != null).x(d => x(d.period)).y(d => y(d[name]));
        svg.append("path").datum(periods).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2.2)
          .attr("stroke-dasharray", name.includes("CAMELS") ? "5,4" : "none").attr("d", line);
        svg.selectAll(null).data(periods.filter(d => d[name] != null)).join("circle")
          .attr("cx", d => x(d.period)).attr("cy", d => y(d[name])).attr("r", 3.8).attr("fill", col)
          .on("mousemove", (ev, d) => tip.show(`<strong>${name}</strong><br>${d.period} (${d.events} events)<br>AUROC: ${d[name].toFixed(3)}`, ev))
          .on("mouseleave", () => tip.hide());
      });
    } else {
      const curves = mlView === "roc_wf" ? modelEval.ml.roc_curves_walk_forward : modelEval.ml.roc_curves_tightening;
      const x = d3.scaleLinear().domain([0, 1]).range([m.left, w - m.right]);
      const y = d3.scaleLinear().domain([0, 1]).range([h - m.bottom, m.top]);
      svg.append("g").attr("transform", `translate(0,${h - m.bottom})`).call(d3.axisBottom(x).ticks(5)).attr("color", cAxis);
      svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).ticks(5))
        .call(g => g.selectAll(".tick line").clone().attr("x2", w - m.left - m.right).attr("stroke", cGrid).attr("stroke-dasharray", "3,3"))
        .attr("color", cAxis);
      svg.append("line").attr("x1", x(0)).attr("x2", x(1)).attr("y1", y(0)).attr("y2", y(1))
        .attr("stroke", cAxis).attr("stroke-dasharray", "4,4");

      Object.entries(palette).forEach(([name, col]) => {
        const pts = curves[name] || [];
        const line = d3.line().x(d => x(d.fpr)).y(d => y(d.tpr));
        svg.append("path").datum(pts).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2.2)
          .attr("stroke-dasharray", name.includes("CAMELS") ? "5,4" : "none").attr("d", line);
      });
    }
  }

  function renderImpChart() {
    const box = document.getElementById("ml-imp-chart");
    if (!box || !modelEval || !window.d3) return;
    box.innerHTML = "";
    const rows = (impEra === "tight" ? modelEval.ml.perm_importance_tightening : modelEval.ml.perm_importance_gfc) || [];
    const top = rows.slice(0, 10);
    if (!top.length) return;

    const w = Math.max(300, box.clientWidth || 520);
    const h = 330;
    const m = { top: 14, right: 24, bottom: 32, left: 205 };
    const svg = d3.select(box).append("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("role", "img");

    const cAxis = window.UBFL.getCssVar("--chart-axis");
    const cBar = impEra === "tight" ? window.UBFL.getCssVar("--chart-blue") : window.UBFL.getCssVar("--chart-amber");

    const y = d3.scaleBand().domain(top.map(d => d.label)).range([m.top, h - m.bottom]).padding(0.24);
    const maxV = Math.max(0.01, d3.max(top, d => d.auc_drop_mean) || 0.1);
    const x = d3.scaleLinear().domain([0, maxV * 1.12]).range([m.left, w - m.right]);

    svg.append("g").attr("transform", `translate(0,${h - m.bottom})`).call(d3.axisBottom(x).ticks(4)).attr("color", cAxis);
    svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y)).attr("color", cAxis);

    svg.selectAll("rect.ibar").data(top).join("rect")
      .attr("x", x(0)).attr("y", d => y(d.label)).attr("height", y.bandwidth())
      .attr("width", d => Math.max(0, x(Math.max(0, d.auc_drop_mean)) - x(0)))
      .attr("fill", cBar).attr("rx", 3)
      .on("mousemove", (ev, d) => tip.show(`<strong>${d.label}</strong><br>AUROC drop: ${d.auc_drop_mean.toFixed(4)} ± ${d.auc_drop_std.toFixed(4)}`, ev))
      .on("mouseleave", () => tip.hide());
  }

  document.addEventListener("DOMContentLoaded", async () => {
    tip = window.UBFL.createTooltip();
    const [banksRes, evalRes] = await Promise.all([
      fetch("data/banks_latest.json").then(r => r.json()).catch(() => []),
      fetch("data/model_eval.json").then(r => r.json()).catch(() => null),
    ]);
    allBanks = banksRes;
    modelEval = evalRes;

    ["sim-dr", "sim-run", "sim-hair", "sim-min-assets"].forEach(id => {
      document.getElementById(id).addEventListener("input", runSimulation);
      document.getElementById(id).addEventListener("change", runSimulation);
    });
    document.querySelectorAll(".sim-preset").forEach(btn => {
      btn.addEventListener("click", () => {
        document.getElementById("sim-dr").value = btn.getAttribute("data-dr");
        document.getElementById("sim-run").value = btn.getAttribute("data-run");
        document.getElementById("sim-hair").value = btn.getAttribute("data-hair");
        runSimulation();
      });
    });

    document.querySelectorAll(".ml-chart-tab").forEach(btn => {
      btn.addEventListener("click", () => {
        mlView = btn.getAttribute("data-view");
        document.querySelectorAll(".ml-chart-tab").forEach(b => {
          b.classList.toggle("btn-primary", b === btn);
          b.classList.toggle("btn-outline", b !== btn);
        });
        renderMlPerfChart();
      });
    });
    document.querySelectorAll(".imp-tab").forEach(btn => {
      btn.addEventListener("click", () => {
        impEra = btn.getAttribute("data-era");
        document.querySelectorAll(".imp-tab").forEach(b => {
          b.classList.toggle("btn-primary", b === btn);
          b.classList.toggle("btn-outline", b !== btn);
        });
        renderImpChart();
      });
    });

    window.addEventListener("ubfl:themechange", () => { renderMlPerfChart(); renderImpChart(); });
    window.addEventListener("resize", () => { renderMlPerfChart(); renderImpChart(); });

    runSimulation();
    renderBenchmarkTable();
    renderMlPerfChart();
    renderImpChart();
  });
})();
