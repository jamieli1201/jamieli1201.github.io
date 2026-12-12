/* ==========================================================================
   explorer.js — Interactive US State Map, Active Bank Watchlist, Peer Scatter,
   Balance-Sheet Deep-Dive Drawer, and Historical Failure Dossier.
   ========================================================================== */

(function () {
  "use strict";

  const FIPS_TO_ST = {
    "01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE",
    "11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA",
    "20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN",
    "28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM",
    "36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI",
    "45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA",
    "54":"WV","55":"WI","56":"WY","72":"PR","78":"VI","66":"GU"
  };

  let allBanks = [];
  let filteredBanks = [];
  let statesData = [];
  let statesMap = {};
  let failuresData = [];
  let usTopo = null;
  let selectedState = "";
  let selectedCert = null;
  let sortCol = "asset_k";
  let sortDir = -1;
  let currPage = 1;
  const PAGE_SIZE = 35;

  let tip = null;

  function riskBadge(ewPct) {
    if (ewPct === null || ewPct === undefined) return '<span class="badge badge-neutral">—</span>';
    if (ewPct >= 95) return `<span class="badge badge-danger">${ewPct.toFixed(1)}</span>`;
    if (ewPct >= 80) return `<span class="badge badge-warning">${ewPct.toFixed(1)}</span>`;
    return `<span class="badge badge-success">${ewPct.toFixed(1)}</span>`;
  }

  function showBankDetail(b) {
    selectedCert = b.cert;
    const sec = document.getElementById("bank-detail-section");
    sec.style.display = "block";
    document.getElementById("detail-badge").textContent = `CERT ${b.cert} • ${b.tier}`;
    document.getElementById("detail-name").textContent = b.name;
    document.getElementById("detail-sub").textContent =
      `${b.city || ""}, ${b.st || ""} • Primary Regulator: ${b.reg || "—"} • Specialization: ${b.spec || "—"}`;

    const fmtM = (k) => (k == null ? "—" : "$" + (k / 1000).toLocaleString("en-US", { maximumFractionDigits: 1 }) + "M");
    const fmtP = (v, d = 1) => (v == null ? "—" : Number(v).toFixed(d) + "%");
    const items = [
      ["Total Assets", window.UBFL.formatAssetsCompact(b.asset_k)],
      ["Total Deposits", window.UBFL.formatAssetsCompact(b.dep_k)],
      ["Est. Uninsured Deposits", `${window.UBFL.formatAssetsCompact(b.unins_k)} (${fmtP(b.unins_pct)})`],
      ["Cash & Balances", fmtM(b.cash_k)],
      ["Reported Tier 1 Lev.", fmtP(b.t1_lev, 2)],
      ["Full-MTM Tier 1 Lev.", fmtP(b.mtm_t1_lev, 2)],
      ["HTM Unrealized Gain/Loss", fmtM(b.htm_unr_k)],
      ["AFS Unrealized Gain/Loss", fmtM(b.afs_unr_k)],
      ["Total Unrealized / Equity", fmtP(b.unr_eq_pct, 1)],
      ["Pledged Securities", fmtM(b.pledged_k)],
      ["Uninsured Liq. Coverage", b.liq_cov == null ? "—" : b.liq_cov.toFixed(2) + "x"],
      ["FHLB Advances / Assets", fmtP(b.fhlb_pct, 2)],
      ["CRE / Total Assets", fmtP(b.cre_tot_pct, 1)],
      ["Noncurrent Loans %", fmtP(b.ncl_pct, 2)],
      ["Annualized Deposit Cost", fmtP(b.dep_cost, 2)],
      ["ML Risk vs CAMELS Pct", `${fmtP(b.ew_pct, 1)} vs ${fmtP(b.camels_pct, 1)}`],
    ];
    document.getElementById("detail-metrics").innerHTML = items
      .map(([lbl, val]) => `<div class="metric-tile"><div class="m-label">${lbl}</div><div class="m-val tabular">${window.UBFL.escapeHtml(val)}</div></div>`)
      .join("");
    sec.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderMap() {
    const box = document.getElementById("state-map-box");
    if (!box || !usTopo || !window.d3 || !window.topojson) return;
    box.innerHTML = "";
    const metric = document.getElementById("map-metric").value;
    const w = Math.max(300, box.clientWidth || 520);
    const h = 330;

    const svg = d3.select(box).append("svg")
      .attr("viewBox", `0 0 ${w} ${h}`)
      .attr("role", "img")
      .attr("aria-label", "Choropleth map of U.S. banking fragility by state");

    const statesGeo = topojson.feature(usTopo, usTopo.objects.states);
    const projection = d3.geoAlbersUsa().fitSize([w - 16, h - 24], statesGeo);
    const path = d3.geoPath().projection(projection);

    const vals = statesData.map(d => d[metric]).filter(v => v != null);
    const ext = d3.extent(vals);
    const reverseScale = metric === "w_mtm_t1_lev" || metric === "med_unreal_eq_pct";
    const interpolator = reverseScale
      ? (t => d3.interpolateYlOrRd(1 - t))
      : d3.interpolateYlOrRd;
    const color = d3.scaleSequential(interpolator).domain(ext[0] === ext[1] ? [0, 1] : ext);

    svg.selectAll("path.state-path")
      .data(statesGeo.features)
      .join("path")
      .attr("class", d => {
        const st = FIPS_TO_ST[String(d.id).padStart(2, "0")];
        return "state-path" + (st === selectedState ? " active-state" : "");
      })
      .attr("d", path)
      .attr("fill", d => {
        const st = FIPS_TO_ST[String(d.id).padStart(2, "0")];
        const rec = statesMap[st];
        if (!rec || rec[metric] == null) return window.UBFL.getCssVar("--bg-surface-alt");
        return color(rec[metric]);
      })
      .on("mousemove", (ev, d) => {
        const st = FIPS_TO_ST[String(d.id).padStart(2, "0")];
        const rec = statesMap[st];
        if (!rec) {
          tip.show(`<strong>${d.properties?.name || st}</strong><br>No FDIC HQ institutions`, ev);
          return;
        }
        tip.show(
          `<strong>${rec.state}</strong> (${rec.n_banks} active banks, $${rec.assets_b.toFixed(1)}B)<br>` +
          `Weighted Uninsured: ${rec.w_unins_share_dom ?? "—"}%<br>` +
          `Weighted MTM Tier 1 Lev: ${rec.w_mtm_t1_lev ?? "—"}%<br>` +
          `Median Unrealized/Eq: ${rec.med_unreal_eq_pct ?? "—"}%<br>` +
          `Failures 1994–2026: ${rec.failures_all} (GFC: ${rec.failures_gfc})`,
          ev
        );
      })
      .on("mouseleave", () => tip.hide())
      .on("click", (_, d) => {
        const st = FIPS_TO_ST[String(d.id).padStart(2, "0")];
        if (!st) return;
        selectedState = selectedState === st ? "" : st;
        document.getElementById("f-state").value = selectedState;
        updateAll();
      });

    // Update state summary bar
    const sBar = document.getElementById("state-summary-bar");
    if (selectedState && statesMap[selectedState]) {
      const r = statesMap[selectedState];
      sBar.innerHTML = `<strong>${r.state}:</strong> ${r.n_banks} active banks ($${r.assets_b.toLocaleString()}B assets) • Weighted Uninsured: ${r.w_unins_share_dom}% • MTM Tier 1 Lev: ${r.w_mtm_t1_lev}% • Historical Failures: ${r.failures_all}`;
    } else {
      sBar.textContent = "Showing all U.S. states and territories. Click any state to filter.";
    }
  }

  function renderScatter() {
    const box = document.getElementById("peer-scatter-box");
    if (!box || !window.d3) return;
    box.innerHTML = "";

    const sample = filteredBanks
      .filter(b => b.unins_pct != null && b.mtm_t1_lev != null && b.mtm_t1_lev >= -5 && b.mtm_t1_lev <= 25)
      .slice(0, 350);

    document.getElementById("scatter-count-badge").textContent = `${sample.length} plotted`;
    const w = Math.max(300, box.clientWidth || 520);
    const h = 330;
    const m = { top: 18, right: 20, bottom: 38, left: 46 };

    const svg = d3.select(box).append("svg")
      .attr("viewBox", `0 0 ${w} ${h}`)
      .attr("role", "img")
      .attr("aria-label", "Scatter plot of Full-MTM Tier 1 Leverage versus Uninsured Deposit Share");

    const cGrid = window.UBFL.getCssVar("--chart-grid");
    const cAxis = window.UBFL.getCssVar("--chart-axis");
    const cRed = window.UBFL.getCssVar("--chart-red");
    const cBlue = window.UBFL.getCssVar("--chart-blue");
    const cAmber = window.UBFL.getCssVar("--chart-amber");

    const x = d3.scaleLinear().domain([0, 100]).range([m.left, w - m.right]);
    const y = d3.scaleLinear().domain([0, 22]).range([h - m.bottom, m.top]);

    svg.append("g").attr("transform", `translate(0,${h - m.bottom})`)
      .call(d3.axisBottom(x).ticks(5).tickFormat(d => d + "%")).attr("color", cAxis);
    svg.append("g").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).ticks(5).tickFormat(d => d + "%"))
      .call(g => g.selectAll(".tick line").clone().attr("x2", w - m.left - m.right).attr("stroke", cGrid).attr("stroke-dasharray", "3,3"))
      .attr("color", cAxis);

    svg.append("line")
      .attr("x1", m.left).attr("x2", w - m.right)
      .attr("y1", y(5)).attr("y2", y(5))
      .attr("stroke", cRed).attr("stroke-dasharray", "5,4").attr("stroke-width", 1.3);

    svg.selectAll("circle.bdot")
      .data(sample)
      .join("circle")
      .attr("class", "bdot")
      .attr("cx", d => x(d.unins_pct))
      .attr("cy", d => y(Math.max(0, Math.min(22, d.mtm_t1_lev))))
      .attr("r", d => Math.max(3.2, Math.min(12, Math.sqrt((d.asset_k || 100000) / 1e6) * 1.8)))
      .attr("fill", d => (d.ew_pct >= 95 ? cRed : d.ew_pct >= 80 ? cAmber : cBlue))
      .attr("fill-opacity", 0.65)
      .attr("stroke", d => (d.cert === selectedCert ? "#000" : "none"))
      .attr("stroke-width", 1.8)
      .style("cursor", "pointer")
      .on("mousemove", (ev, d) => {
        tip.show(
          `<strong>${window.UBFL.escapeHtml(d.name)}</strong> (${d.st})<br>` +
          `Assets: ${window.UBFL.formatAssetsCompact(d.asset_k)}<br>` +
          `Uninsured: ${d.unins_pct?.toFixed(1)}% | MTM Lev: ${d.mtm_t1_lev?.toFixed(2)}%<br>` +
          `Unrealized/Eq: ${d.unr_eq_pct?.toFixed(1)}% | EW Pct: ${d.ew_pct?.toFixed(1)}`,
          ev
        );
      })
      .on("mouseleave", () => tip.hide())
      .on("click", (_, d) => showBankDetail(d));
  }

  function applyFilters() {
    const q = document.getElementById("f-search").value.trim().toLowerCase();
    const st = document.getElementById("f-state").value;
    const tier = document.getElementById("f-tier").value;
    const minUnins = Number(document.getElementById("f-min-unins").value || 0);
    const minAstM = Number(document.getElementById("f-min-assets").value || 0);
    const preset = document.getElementById("f-preset").value;

    selectedState = st;
    document.getElementById("lbl-min-unins").textContent = minUnins + "%";

    filteredBanks = allBanks.filter(b => {
      if (st && b.st !== st) return false;
      if (tier && b.tier !== tier) return false;
      if (minUnins > 0 && (b.unins_pct == null || b.unins_pct < minUnins)) return false;
      if (minAstM > 0 && (b.asset_k || 0) < minAstM * 1000) return false;
      if (preset === "dual" && !((b.mtm_t1_lev ?? 99) < 6.0 && (b.unins_pct ?? 0) >= 40)) return false;
      if (preset === "high_ew" && (b.ew_pct ?? 0) < 95) return false;
      if (preset === "cre_heavy" && (b.cre_tot_pct ?? 0) < 30) return false;
      if (q) {
        const hay = `${b.name} ${b.city || ""} ${b.cert}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    filteredBanks.sort((a, b) => {
      const va = a[sortCol];
      const vb = b[sortCol];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string") return va.localeCompare(vb) * sortDir;
      return (va - vb) * sortDir;
    });
    currPage = 1;
  }

  function renderActiveTable() {
    const tbody = document.getElementById("active-tbody");
    const total = filteredBanks.length;
    const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    currPage = Math.min(currPage, totalPages);
    const slice = filteredBanks.slice((currPage - 1) * PAGE_SIZE, currPage * PAGE_SIZE);

    const sumAstT = filteredBanks.reduce((acc, b) => acc + (b.asset_k || 0), 0) / 1e9;
    document.getElementById("active-count-summary").textContent =
      `Showing ${slice.length} of ${total.toLocaleString()} matching banks ($${sumAstT.toFixed(2)}T combined assets). Click any row to inspect.`;
    document.getElementById("page-indicator").textContent = `Page ${currPage} / ${totalPages}`;
    document.getElementById("prev-page-btn").disabled = currPage <= 1;
    document.getElementById("next-page-btn").disabled = currPage >= totalPages;

    const fmtPct = (v, d = 1) => (v == null ? "—" : Number(v).toFixed(d) + "%");
    tbody.innerHTML = slice.map(b => `
      <tr class="clickable${b.cert === selectedCert ? " selected" : ""}" tabindex="0" data-cert="${b.cert}">
        <td><strong>${window.UBFL.escapeHtml(b.name)}</strong><br><span class="xs muted">CERT ${b.cert}</span></td>
        <td>${window.UBFL.escapeHtml(b.st || "—")}</td>
        <td class="num tabular">${window.UBFL.formatAssetsCompact(b.asset_k)}</td>
        <td class="num tabular">${fmtPct(b.t1_lev, 2)}</td>
        <td class="num tabular" style="color:${(b.mtm_t1_lev ?? 9) < 5 ? "var(--status-danger)" : "inherit"}; font-weight:${(b.mtm_t1_lev ?? 9) < 5 ? 700 : 400};">${fmtPct(b.mtm_t1_lev, 2)}</td>
        <td class="num tabular">${fmtPct(b.unins_pct, 1)}</td>
        <td class="num tabular">${fmtPct(b.unr_eq_pct, 1)}</td>
        <td class="num tabular">${b.liq_cov == null ? "—" : b.liq_cov.toFixed(2) + "x"}</td>
        <td class="num tabular">${fmtPct(b.cre_tot_pct, 1)}</td>
        <td class="num tabular">${riskBadge(b.ew_pct)}</td>
      </tr>
    `).join("");

    tbody.querySelectorAll("tr").forEach(tr => {
      const openBank = () => {
        const cert = Number(tr.getAttribute("data-cert"));
        const bank = allBanks.find(x => x.cert === cert);
        if (bank) {
          showBankDetail(bank);
          renderActiveTable();
          renderScatter();
        }
      };
      tr.addEventListener("click", openBank);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openBank(); }
      });
    });
  }

  function renderFailuresTable() {
    const q = document.getElementById("fail-search").value.trim().toLowerCase();
    const reg = document.getElementById("fail-regime").value;
    const sortBy = document.getElementById("fail-sort").value;

    let rows = failuresData.filter(f => {
      if (selectedState && f.PSTALP !== selectedState) return false;
      if (reg && f.fail_regime !== reg) return false;
      if (q) {
        const hay = `${f.NAME} ${f.CERT} ${f.CITYST || ""} ${f.BIDNAME || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    rows.sort((a, b) => {
      const va = a[sortBy], vb = b[sortBy];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string") return vb.localeCompare(va);
      return vb - va;
    });

    document.getElementById("fail-count-summary").textContent =
      `Showing ${Math.min(rows.length, 200)} of ${rows.length} failed banks${selectedState ? " in " + selectedState : ""}.`;
    const fmt = (v, d = 1) => (v == null ? "—" : Number(v).toFixed(d));
    document.getElementById("failures-tbody").innerHTML = rows.slice(0, 200).map(f => `
      <tr>
        <td><strong>${window.UBFL.escapeHtml(f.NAME)}</strong><br><span class="xs muted">CERT ${f.CERT} • Acq: ${window.UBFL.escapeHtml(f.BIDNAME || "None")}</span></td>
        <td>${window.UBFL.escapeHtml(f.PSTALP || "—")}</td>
        <td class="tabular">${window.UBFL.escapeHtml(f.fail_date_str || "—")}</td>
        <td class="num tabular">${f.qbf_assets_m == null ? "—" : "$" + Number(f.qbf_assets_m).toLocaleString()}</td>
        <td class="num tabular">${f.est_cost_m == null ? "—" : "$" + Number(f.est_cost_m).toLocaleString()}</td>
        <td class="tabular">${window.UBFL.escapeHtml(f.quarter_str || "—")}</td>
        <td class="num tabular">${f.unins_share_dom == null ? "—" : fmt(f.unins_share_dom, 1) + "%"}</td>
        <td class="num tabular">${f.total_unreal_eq_pct == null ? "—" : fmt(f.total_unreal_eq_pct, 1) + "%"}</td>
        <td class="num tabular">${f.RBC1AAJ == null ? "—" : fmt(f.RBC1AAJ, 2) + "%"}</td>
        <td class="num tabular">${f.NCLNLSR == null ? "—" : fmt(f.NCLNLSR, 2) + "%"}</td>
        <td class="num tabular">${f.cre_constr_assets == null ? "—" : fmt(f.cre_constr_assets, 1) + "%"}</td>
      </tr>
    `).join("");
  }

  function updateAll() {
    applyFilters();
    renderMap();
    renderScatter();
    renderActiveTable();
    renderFailuresTable();
  }

  document.addEventListener("DOMContentLoaded", async () => {
    tip = window.UBFL.createTooltip();

    const [banksRes, statesRes, failRes, topoRes] = await Promise.all([
      fetch("data/banks_latest.json").then(r => r.json()).catch(() => []),
      fetch("data/states_summary.json").then(r => r.json()).catch(() => []),
      fetch("data/failures_history.json").then(r => r.json()).catch(() => []),
      fetch("data/us_states_10m.json").then(r => r.json()).catch(() => null),
    ]);

    allBanks = banksRes;
    statesData = statesRes;
    failuresData = failRes;
    usTopo = topoRes;
    statesData.forEach(s => { statesMap[s.state] = s; });

    const stSel = document.getElementById("f-state");
    statesData.slice().sort((a, b) => a.state.localeCompare(b.state)).forEach(s => {
      const opt = document.createElement("option");
      opt.value = s.state;
      opt.textContent = `${s.state} (${s.n_banks})`;
      stSel.appendChild(opt);
    });

    ["f-search", "f-state", "f-tier", "f-min-unins", "f-min-assets", "f-preset"].forEach(id => {
      document.getElementById(id).addEventListener("input", updateAll);
      document.getElementById(id).addEventListener("change", updateAll);
    });

    document.getElementById("map-metric").addEventListener("change", renderMap);
    document.getElementById("clear-state-btn").addEventListener("click", () => {
      selectedState = "";
      document.getElementById("f-state").value = "";
      updateAll();
    });
    document.getElementById("close-detail-btn").addEventListener("click", () => {
      selectedCert = null;
      document.getElementById("bank-detail-section").style.display = "none";
      renderActiveTable();
      renderScatter();
    });

    document.querySelectorAll("#active-table th.sortable").forEach(th => {
      const doSort = () => {
        const col = th.getAttribute("data-sort");
        if (sortCol === col) sortDir *= -1;
        else { sortCol = col; sortDir = col === "name" || col === "st" ? 1 : -1; }
        applyFilters();
        renderActiveTable();
      };
      th.addEventListener("click", doSort);
      th.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); doSort(); }
      });
    });

    document.getElementById("prev-page-btn").addEventListener("click", () => {
      if (currPage > 1) { currPage--; renderActiveTable(); }
    });
    document.getElementById("next-page-btn").addEventListener("click", () => {
      currPage++; renderActiveTable();
    });

    // Tabs
    const tabA = document.getElementById("tab-active-btn");
    const tabF = document.getElementById("tab-failures-btn");
    const panA = document.getElementById("panel-active");
    const panF = document.getElementById("panel-failures");
    tabA.addEventListener("click", () => {
      tabA.setAttribute("aria-selected", "true");
      tabF.setAttribute("aria-selected", "false");
      panA.hidden = false;
      panF.hidden = true;
    });
    tabF.addEventListener("click", () => {
      tabF.setAttribute("aria-selected", "true");
      tabA.setAttribute("aria-selected", "false");
      panF.hidden = false;
      panA.hidden = true;
    });

    ["fail-search", "fail-regime", "fail-sort"].forEach(id => {
      document.getElementById(id).addEventListener("input", renderFailuresTable);
      document.getElementById(id).addEventListener("change", renderFailuresTable);
    });

    window.addEventListener("ubfl:themechange", () => { renderMap(); renderScatter(); });
    window.addEventListener("resize", () => { renderMap(); renderScatter(); });

    updateAll();
  });
})();
