/* Interactive research visualization & results hydration (D3 v7 + Vanilla JS) */
(function () {
  "use strict";

  const US_ATLAS_URL =
    "https://cdn.jsdelivr.net/npm/us-atlas@3/counties-albers-10m.json";

  const SECTOR_PALETTE = {
    "10": "#1e293b",
    "72": "#b91c1c",
    "71": "#d97706",
    "44-45": "#ea580c",
    "54": "#0284c7",
    "62": "#0f766e",
    "31-33": "#6d28d9",
    "23": "#4d7c0f",
  };

  const state = {
    results: null,
    chartData: null,
    mapData: null,
    topo: null,
    countyFeatures: [],
    stateFeatures: [],
    selectedFips: null,
    selectedState: "ALL",
    mapMetric: "emp",
    quarterIdx: 0,
    playTimer: null,
    activeSectors: new Set(["10", "72", "54", "62", "31-33", "44-45"]),
    forestHorizon: "acute",
  };

  /* ------------------------------------------------------------------------
     Helpers: CSS Variables, Formatting, Tooltip, Pure-JS TopoJSON Decoder
     ------------------------------------------------------------------------ */
  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function formatValue(val, fmt) {
    if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
    const num = Number(val);
    switch (fmt) {
      case "int":
        return Math.round(num).toLocaleString("en-US");
      case "float":
        return num.toLocaleString("en-US", { maximumFractionDigits: 2 });
      case "pct":
        return `${num.toFixed(1)}%`;
      case "signed_pct":
        return `${num >= 0 ? "+" : ""}${num.toFixed(1)}%`;
      case "coef":
        return `${num >= 0 ? "+" : ""}${num.toFixed(3)}`;
      case "se":
        return num.toFixed(3);
      case "pval":
        return num < 0.001 ? "< 0.001" : num.toFixed(3);
      case "usd":
        return `$${Math.round(num).toLocaleString("en-US")}`;
      default:
        return String(val);
    }
  }

  function showBanner(msg) {
    const el = document.getElementById("status-banner");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function showTooltip(event, html) {
    const tip = document.getElementById("tooltip");
    if (!tip) return;
    tip.innerHTML = html;
    tip.classList.add("visible");
    tip.setAttribute("aria-hidden", "false");
    const pad = 14;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let x = event.clientX + pad;
    let y = event.clientY + pad;
    const rect = tip.getBoundingClientRect();
    if (x + rect.width > vw - 10) x = Math.max(8, event.clientX - rect.width - pad);
    if (y + rect.height > vh - 10) y = Math.max(8, event.clientY - rect.height - pad);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTooltip() {
    const tip = document.getElementById("tooltip");
    if (!tip) return;
    tip.classList.remove("visible");
    tip.setAttribute("aria-hidden", "true");
  }

  function decodeTopoArcs(topology) {
    const tf = topology.transform;
    return topology.arcs.map((arc) => {
      let x = 0;
      let y = 0;
      return arc.map((pt) => {
        if (tf) {
          x += pt[0];
          y += pt[1];
          return [x * tf.scale[0] + tf.translate[0], y * tf.scale[1] + tf.translate[1]];
        }
        return [pt[0], pt[1]];
      });
    });
  }

  function stitchRing(arcIndices, decodedArcs) {
    const coords = [];
    for (let i = 0; i < arcIndices.length; i++) {
      const idx = arcIndices[i];
      const arc = idx < 0 ? decodedArcs[~idx].slice().reverse() : decodedArcs[idx];
      for (let j = i === 0 ? 0 : 1; j < arc.length; j++) {
        coords.push(arc[j]);
      }
    }
    return coords;
  }

  function topoToGeoFeatures(topology, objectKey) {
    const obj = topology.objects && topology.objects[objectKey];
    if (!obj) return [];
    const decodedArcs = decodeTopoArcs(topology);
    const geoms = obj.type === "GeometryCollection" ? obj.geometries : [obj];
    return geoms
      .map((g) => {
        let geometry = null;
        if (g.type === "Polygon") {
          geometry = {
            type: "Polygon",
            coordinates: g.arcs.map((ring) => stitchRing(ring, decodedArcs)),
          };
        } else if (g.type === "MultiPolygon") {
          geometry = {
            type: "MultiPolygon",
            coordinates: g.arcs.map((poly) =>
              poly.map((ring) => stitchRing(ring, decodedArcs))
            ),
          };
        }
        return geometry
          ? {
              type: "Feature",
              id: g.id !== undefined ? String(g.id).padStart(objectKey === "counties" ? 5 : 2, "0") : null,
              properties: g.properties || {},
              geometry,
            }
          : null;
      })
      .filter(Boolean);
  }

  /* ------------------------------------------------------------------------
     Theme & Result Hydration
     ------------------------------------------------------------------------ */
  function initThemeToggle() {
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    const saved = localStorage.getItem("research-theme");
    const prefersDark =
      window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const initial = saved || (prefersDark ? "dark" : "light");
    applyTheme(initial);

    btn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("research-theme", next);
      redrawAllVisuals();
    });

    function applyTheme(mode) {
      document.documentElement.setAttribute("data-theme", mode);
      btn.textContent = mode === "dark" ? "Light mode" : "Dark mode";
      btn.setAttribute("aria-pressed", mode === "dark" ? "true" : "false");
    }
  }

  function hydrateResults(results) {
    const slots = document.querySelectorAll("[data-result]");
    slots.forEach((el) => {
      const key = el.getAttribute("data-result");
      const fmt = el.getAttribute("data-format") || "str";
      if (key && Object.prototype.hasOwnProperty.call(results, key)) {
        el.textContent = formatValue(results[key], fmt);
        el.classList.remove("is-pending");
      }
    });
  }

  /* ------------------------------------------------------------------------
     1. Interactive Sectoral Trajectory Explorer
     ------------------------------------------------------------------------ */
  function initSectorExplorer() {
    const cd = state.chartData;
    if (!cd) return;

    const scopeSel = document.getElementById("sector-scope");
    const metricSel = document.getElementById("sector-metric");
    const pillsWrap = document.getElementById("sector-pills");

    cd.state_summary
      .slice()
      .sort((a, b) => a.state_name.localeCompare(b.state_name))
      .forEach((st) => {
        const opt = document.createElement("option");
        opt.value = st.state_fips;
        opt.textContent = `${st.state_name} (${st.state_abbr})`;
        scopeSel.appendChild(opt);
      });

    function renderPills() {
      pillsWrap.innerHTML = "";
      cd.national_sectors.forEach((sec) => {
        const btn = document.createElement("button");
        btn.type = "button";
        const isOn = state.activeSectors.has(sec.code);
        btn.className = `sector-pill${isOn ? "" : " is-off"}`;
        btn.setAttribute("aria-pressed", isOn ? "true" : "false");
        const color = SECTOR_PALETTE[sec.code] || cssVar("--chart-primary");
        btn.innerHTML = `<span class="pill-swatch" style="background:${color}"></span>${sec.short} (${sec.code})`;
        btn.addEventListener("click", () => {
          if (state.activeSectors.has(sec.code) && state.activeSectors.size > 1) {
            state.activeSectors.delete(sec.code);
          } else {
            state.activeSectors.add(sec.code);
          }
          renderPills();
          renderSectorChart();
        });
        pillsWrap.appendChild(btn);
      });
    }

    scopeSel.addEventListener("change", () => {
      if (scopeSel.value !== "US" && metricSel.value === "estabs_pct") {
        metricSel.value = "emp_pct";
      }
      renderSectorChart();
    });
    metricSel.addEventListener("change", () => {
      if (scopeSel.value !== "US" && metricSel.value === "estabs_pct") {
        metricSel.value = "emp_pct";
      }
      renderSectorChart();
    });

    renderPills();
    renderSectorChart();
  }

  function renderSectorChart() {
    const cd = state.chartData;
    const container = document.getElementById("sector-chart");
    if (!cd || !container || typeof d3 === "undefined") return;
    container.innerHTML = "";

    const scope = document.getElementById("sector-scope").value;
    const metric = document.getElementById("sector-metric").value;
    const quarters = cd.quarters;

    let seriesList = [];
    if (scope === "US") {
      seriesList = cd.national_sectors
        .filter((s) => state.activeSectors.has(s.code))
        .map((s) => ({
          code: s.code,
          name: s.short,
          values: s[metric] || [],
        }));
    } else {
      const stObj = cd.state_series && cd.state_series[scope];
      if (stObj && stObj.sectors) {
        seriesList = cd.national_sectors
          .filter((s) => state.activeSectors.has(s.code) && stObj.sectors[s.code])
          .map((s) => ({
            code: s.code,
            name: s.short,
            values: stObj.sectors[s.code][metric] || [],
          }));
      }
    }

    const width = 820;
    const height = 340;
    const margin = { top: 20, right: 24, bottom: 48, left: 56 };
    const innerW = width - margin.left - margin.right;
    const innerH = height - margin.top - margin.bottom;

    const allVals = seriesList.flatMap((s) => s.values.filter((v) => v !== null));
    const minY = Math.min(-10, d3.min(allVals) ?? -10);
    const maxY = Math.max(10, d3.max(allVals) ?? 10);
    const padY = (maxY - minY) * 0.08;

    const x = d3.scalePoint().domain(quarters).range([0, innerW]);
    const y = d3.scaleLinear().domain([minY - padY, maxY + padY]).nice().range([innerH, 0]);

    const svg = d3
      .select(container)
      .append("svg")
      .attr("viewBox", `0 0 ${width} ${height}`)
      .attr("role", "img")
      .attr("aria-label", "Quarterly industry recovery chart");

    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

    // Gridlines
    g.append("g")
      .call(d3.axisLeft(y).ticks(6).tickSize(-innerW).tickFormat(""))
      .call((gg) => gg.selectAll("line").attr("stroke", cssVar("--chart-grid")).attr("stroke-dasharray", "3,3"))
      .call((gg) => gg.select(".domain").remove());

    // Zero baseline & 2020 Q1 onset
    g.append("line")
      .attr("x1", 0)
      .attr("x2", innerW)
      .attr("y1", y(0))
      .attr("y2", y(0))
      .attr("stroke", cssVar("--chart-axis"))
      .attr("stroke-width", 1.2);

    if (quarters.includes("2020 Q1")) {
      const onsetX = x("2020 Q1");
      g.append("line")
        .attr("x1", onsetX)
        .attr("x2", onsetX)
        .attr("y1", 0)
        .attr("y2", innerH)
        .attr("stroke", cssVar("--chart-neutral"))
        .attr("stroke-dasharray", "4,4");
    }

    const lineGen = d3
      .line()
      .defined((_, i) => _ !== null && _ !== undefined)
      .x((_, i) => x(quarters[i]))
      .y((d) => y(d));

    seriesList.forEach((sec) => {
      const color = SECTOR_PALETTE[sec.code] || cssVar("--chart-primary");
      g.append("path")
        .datum(sec.values)
        .attr("fill", "none")
        .attr("stroke", color)
        .attr("stroke-width", sec.code === "10" ? 2.6 : 2)
        .attr("stroke-dasharray", sec.code === "10" ? "6,3" : null)
        .attr("d", lineGen);
    });

    const tickQuarters = quarters.filter((q) => q.endsWith("Q1"));
    g.append("g")
      .attr("transform", `translate(0,${innerH})`)
      .call(d3.axisBottom(x).tickValues(tickQuarters))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--chart-axis")).attr("font-size", "11px"))
      .call((gg) => gg.select(".domain").attr("stroke", cssVar("--chart-axis")));

    g.append("g")
      .call(d3.axisLeft(y).ticks(6).tickFormat((d) => `${d > 0 ? "+" : ""}${d}%`))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--chart-axis")).attr("font-size", "11px"))
      .call((gg) => gg.select(".domain").remove());

    // Hover crosshair
    const focusLine = g
      .append("line")
      .attr("y1", 0)
      .attr("y2", innerH)
      .attr("stroke", cssVar("--color-accent"))
      .attr("stroke-width", 1)
      .style("opacity", 0);

    g.append("rect")
      .attr("width", innerW)
      .attr("height", innerH)
      .attr("fill", "transparent")
      .on("mousemove", (event) => {
        const [mx] = d3.pointer(event);
        const step = innerW / Math.max(1, quarters.length - 1);
        const idx = Math.max(0, Math.min(quarters.length - 1, Math.round(mx / step)));
        const q = quarters[idx];
        const qx = x(q);
        focusLine.attr("x1", qx).attr("x2", qx).style("opacity", 1);
        const rows = seriesList
          .map((s) => {
            const v = s.values[idx];
            const color = SECTOR_PALETTE[s.code] || cssVar("--chart-primary");
            return `<div><span style="color:${color}">&bull;</span> ${s.name}: <strong>${formatValue(v, "signed_pct")}</strong></div>`;
          })
          .join("");
        showTooltip(event, `<strong>${q}</strong>${rows}`);
      })
      .on("mouseleave", () => {
        focusLine.style("opacity", 0);
        hideTooltip();
      });
  }

  /* ------------------------------------------------------------------------
     2. Interactive County Choropleth Map & County Inspector
     ------------------------------------------------------------------------ */
  function initCountyMap() {
    const md = state.mapData;
    const cd = state.chartData;
    const stage = document.getElementById("map-stage");
    if (!md || !stage || typeof d3 === "undefined") return;

    const quarters = md.quarters;
    state.quarterIdx = quarters.length - 1;

    const slider = document.getElementById("map-quarter-slider");
    const qLabel = document.getElementById("map-quarter-label");
    const metricSel = document.getElementById("map-metric");
    const stateSel = document.getElementById("map-state-filter");
    const searchInput = document.getElementById("county-search");
    const datalist = document.getElementById("county-datalist");
    const playBtn = document.getElementById("map-play-btn");
    const resetBtn = document.getElementById("map-reset-zoom");

    slider.max = String(quarters.length - 1);
    slider.value = String(state.quarterIdx);
    qLabel.textContent = quarters[state.quarterIdx];

    if (cd && cd.state_summary) {
      cd.state_summary
        .slice()
        .sort((a, b) => a.state_name.localeCompare(b.state_name))
        .forEach((st) => {
          const opt = document.createElement("option");
          opt.value = st.state_fips;
          opt.textContent = `${st.state_name} (${st.state_abbr})`;
          stateSel.appendChild(opt);
        });
    }

    // Build searchable county datalist
    const labelToFips = new Map();
    Object.entries(md.counties).forEach(([fips, info]) => {
      const label = `${info.n}, ${info.s} (${fips})`;
      labelToFips.set(label, fips);
      const opt = document.createElement("option");
      opt.value = label;
      datalist.appendChild(opt);
    });

    searchInput.addEventListener("change", () => {
      const val = searchInput.value.trim();
      const matched = labelToFips.get(val);
      if (matched) {
        selectCounty(matched);
      } else {
        const lower = val.toLowerCase();
        const hit = Object.entries(md.counties).find(
          ([, info]) => `${info.n}, ${info.s}`.toLowerCase().includes(lower)
        );
        if (hit) selectCounty(hit[0]);
      }
    });

    slider.addEventListener("input", () => {
      state.quarterIdx = Number(slider.value);
      qLabel.textContent = quarters[state.quarterIdx];
      updateMapColors();
      if (state.selectedFips) updateInspector(state.selectedFips);
    });

    metricSel.addEventListener("change", () => {
      state.mapMetric = metricSel.value;
      updateMapColors();
    });

    stateSel.addEventListener("change", () => {
      state.selectedState = stateSel.value;
      zoomToState(state.selectedState);
    });

    resetBtn.addEventListener("click", () => {
      stateSel.value = "ALL";
      state.selectedState = "ALL";
      zoomToState("ALL");
    });

    playBtn.addEventListener("click", () => {
      if (state.playTimer) {
        clearInterval(state.playTimer);
        state.playTimer = null;
        playBtn.textContent = "Play";
        return;
      }
      playBtn.textContent = "Pause";
      state.playTimer = setInterval(() => {
        state.quarterIdx = (state.quarterIdx + 1) % quarters.length;
        slider.value = String(state.quarterIdx);
        qLabel.textContent = quarters[state.quarterIdx];
        updateMapColors();
        if (state.selectedFips) updateInspector(state.selectedFips);
      }, 450);
    });

    // Fetch TopoJSON from jsDelivr
    fetch(US_ATLAS_URL)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((topology) => {
        state.topo = topology;
        state.countyFeatures = topoToGeoFeatures(topology, "counties");
        state.stateFeatures = topoToGeoFeatures(topology, "states");
        drawMapSvg();
        updateMapColors();
        // Default select a well-known illustrative county (e.g., Clark County NV 32003 or first county)
        const defaultFips = md.counties["32003"]
          ? "32003"
          : Object.keys(md.counties)[0];
        if (defaultFips) selectCounty(defaultFips);
      })
      .catch(() => {
        stage.innerHTML =
          '<p style="padding:1rem;font-size:0.9rem;">Map geometry unavailable offline (could not load <code>us-atlas</code> from jsDelivr). State tables, event studies, and sector charts below remain active.</p>';
      });
  }

  function drawMapSvg() {
    const stage = document.getElementById("map-stage");
    stage.innerHTML = "";
    const path = d3.geoPath();

    const svg = d3
      .select(stage)
      .append("svg")
      .attr("id", "county-map-svg")
      .attr("viewBox", "0 0 975 610")
      .attr("role", "img")
      .attr("aria-label", "U.S. County Labor Market Recovery Choropleth Map");

    const zoomLayer = svg.append("g").attr("id", "map-zoom-layer");

    zoomLayer
      .append("g")
      .attr("id", "counties-layer")
      .selectAll("path")
      .data(state.countyFeatures)
      .join("path")
      .attr("class", "county-path")
      .attr("data-fips", (d) => d.id)
      .attr("d", path)
      .attr("stroke", cssVar("--map-stroke"))
      .attr("stroke-width", 0.35)
      .style("cursor", "pointer")
      .on("mousemove", (event, d) => {
        const info = state.mapData.counties[d.id];
        const q = state.mapData.quarters[state.quarterIdx];
        if (!info) {
          const isCT = d.id && d.id.startsWith("09");
          showTooltip(
            event,
            `<strong>${d.properties.name || "County"} (${d.id})</strong><br>${
              isCT
                ? "Excluded: CT switched to Planning Regions in 2024 Q1"
                : "Excluded from balanced panel (suppressed/incomplete)"
            }`
          );
          return;
        }
        const metricVal = getCountyMetricValue(info, state.mapMetric, state.quarterIdx);
        const metricLabel =
          state.mapMetric === "hc"
            ? "2019 High-Contact Share"
            : `${q} vs. 2019`;
        const formatted =
          state.mapMetric === "hc"
            ? formatValue(metricVal, "pct")
            : formatValue(metricVal, "signed_pct");
        showTooltip(
          event,
          `<strong>${info.n}, ${info.s}</strong> (${info.m})<br>` +
            `${metricLabel}: <strong>${formatted}</strong><br>` +
            `2019 Employment: ${formatValue(info.e19, "int")}<br>` +
            `2019 High-Contact Share: ${formatValue(info.hc, "pct")}`
        );
      })
      .on("mouseleave", hideTooltip)
      .on("click", (_, d) => {
        if (state.mapData.counties[d.id]) selectCounty(d.id);
      });

    zoomLayer
      .append("g")
      .attr("id", "states-layer")
      .selectAll("path")
      .data(state.stateFeatures)
      .join("path")
      .attr("d", path)
      .attr("fill", "none")
      .attr("stroke", cssVar("--map-state-stroke"))
      .attr("stroke-width", 0.9)
      .style("pointer-events", "none");
  }

  function getCountyMetricValue(info, metric, qIdx) {
    if (!info) return null;
    if (metric === "hc") return info.hc;
    const arr = info[metric];
    return arr ? arr[qIdx] : null;
  }

  function updateMapColors() {
    const md = state.mapData;
    if (!md) return;
    const metric = state.mapMetric;
    const qIdx = state.quarterIdx;

    const legendMin = document.getElementById("legend-min");
    const legendMax = document.getElementById("legend-max");
    const legendGrad = document.getElementById("legend-gradient");

    let colorScale;
    if (metric === "hc") {
      colorScale = d3.scaleSequential([5, 42], d3.interpolateYlOrBr);
      legendMin.textContent = "5% High-Contact";
      legendMax.textContent = "42%+ High-Contact";
      legendGrad.className = "legend-gradient legend-gradient--sequential";
    } else {
      const bound = 20;
      colorScale = d3.scaleDiverging([-bound, 0, bound], d3.interpolateRdBu);
      legendMin.textContent = `-${bound}%`;
      legendMax.textContent = `+${bound}%`;
      legendGrad.className = "legend-gradient legend-gradient--diverging";
    }

    const missingColor = cssVar("--map-missing");
    d3.selectAll(".county-path")
      .attr("fill", (d) => {
        const info = md.counties[d.id];
        const v = getCountyMetricValue(info, metric, qIdx);
        return v === null || v === undefined ? missingColor : colorScale(v);
      })
      .attr("opacity", (d) => {
        if (state.selectedState === "ALL") return 1;
        return d.id && d.id.startsWith(state.selectedState) ? 1 : 0.16;
      });
  }

  function zoomToState(stateFips) {
    const layer = d3.select("#map-zoom-layer");
    if (layer.empty()) return;
    if (stateFips === "ALL") {
      layer.transition().duration(450).attr("transform", "translate(0,0) scale(1)");
      updateMapColors();
      return;
    }
    const feat = state.stateFeatures.find((f) => f.id === stateFips);
    if (!feat) return;
    const path = d3.geoPath();
    const [[x0, y0], [x1, y1]] = path.bounds(feat);
    const scale = Math.min(7, 0.86 / Math.max((x1 - x0) / 975, (y1 - y0) / 610));
    const tx = 975 / 2 - (scale * (x0 + x1)) / 2;
    const ty = 610 / 2 - (scale * (y0 + y1)) / 2;
    layer
      .transition()
      .duration(450)
      .attr("transform", `translate(${tx},${ty}) scale(${scale})`);
    updateMapColors();
  }

  function selectCounty(fips) {
    state.selectedFips = fips;
    d3.selectAll(".county-path")
      .attr("stroke", (d) =>
        d.id === fips ? cssVar("--color-accent") : cssVar("--map-stroke")
      )
      .attr("stroke-width", (d) => (d.id === fips ? 2.2 : 0.35));
    updateInspector(fips);
  }

  function updateInspector(fips) {
    const md = state.mapData;
    const info = md && md.counties[fips];
    if (!info) return;

    const q = md.quarters[state.quarterIdx];
    document.getElementById("inspector-title").textContent = `${info.n}, ${info.s}`;
    document.getElementById("inspector-subtitle").textContent = `FIPS ${fips} • RUCC ${
      info.r || "N/A"
    } • 2019 Avg Weekly Wage: ${formatValue(info.w19, "usd")}`;
    document.getElementById("insp-metro").textContent = info.m;
    document.getElementById("insp-emp19").textContent = formatValue(info.e19, "int");
    document.getElementById("insp-hc").textContent = formatValue(info.hc, "pct");
    document.getElementById("insp-curr").textContent = `${formatValue(
      info.emp[state.quarterIdx],
      "signed_pct"
    )} (${q})`;

    renderCountySparkline(info);
  }

  function renderCountySparkline(info) {
    const wrap = document.getElementById("inspector-sparkline");
    const md = state.mapData;
    if (!wrap || !md || typeof d3 === "undefined") return;
    wrap.innerHTML = "";

    const quarters = md.quarters;
    const w = 340;
    const h = 190;
    const margin = { top: 16, right: 14, bottom: 28, left: 42 };
    const iw = w - margin.left - margin.right;
    const ih = h - margin.top - margin.bottom;

    const all = [...info.emp, ...info.wage, ...md.national_emp_pct].filter(
      (v) => v !== null
    );
    const minY = Math.min(-15, d3.min(all) ?? -15);
    const maxY = Math.max(15, d3.max(all) ?? 15);

    const x = d3.scalePoint().domain(quarters).range([0, iw]);
    const y = d3.scaleLinear().domain([minY - 3, maxY + 3]).nice().range([ih, 0]);

    const svg = d3
      .select(wrap)
      .append("svg")
      .attr("viewBox", `0 0 ${w} ${h}`);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

    g.append("line")
      .attr("x1", 0)
      .attr("x2", iw)
      .attr("y1", y(0))
      .attr("y2", y(0))
      .attr("stroke", cssVar("--chart-axis"))
      .attr("stroke-dasharray", "3,3");

    const mkLine = d3
      .line()
      .defined((d) => d !== null)
      .x((_, i) => x(quarters[i]))
      .y((d) => y(d));

    g.append("path")
      .datum(md.national_emp_pct)
      .attr("fill", "none")
      .attr("stroke", cssVar("--chart-neutral"))
      .attr("stroke-width", 1.4)
      .attr("stroke-dasharray", "4,3")
      .attr("d", mkLine);

    g.append("path")
      .datum(info.wage)
      .attr("fill", "none")
      .attr("stroke", cssVar("--chart-secondary"))
      .attr("stroke-width", 1.7)
      .attr("d", mkLine);

    g.append("path")
      .datum(info.emp)
      .attr("fill", "none")
      .attr("stroke", cssVar("--chart-primary"))
      .attr("stroke-width", 2.3)
      .attr("d", mkLine);

    // Highlight current slider quarter
    const qx = x(quarters[state.quarterIdx]);
    g.append("line")
      .attr("x1", qx)
      .attr("x2", qx)
      .attr("y1", 0)
      .attr("y2", ih)
      .attr("stroke", cssVar("--color-accent"))
      .attr("stroke-width", 1.2);

    const tickQ = quarters.filter((q) => q.endsWith("Q1") && Number(q.slice(0, 4)) % 2 === 0);
    g.append("g")
      .attr("transform", `translate(0,${ih})`)
      .call(d3.axisBottom(x).tickValues(tickQ).tickFormat((q) => q.slice(0, 4)))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--chart-axis")).attr("font-size", "10px"));

    g.append("g")
      .call(d3.axisLeft(y).ticks(4).tickFormat((d) => `${d > 0 ? "+" : ""}${d}%`))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--chart-axis")).attr("font-size", "10px"))
      .call((gg) => gg.select(".domain").remove());

    // Compact legend
    g.append("text")
      .attr("x", 4)
      .attr("y", -4)
      .attr("font-size", "9.5px")
      .attr("fill", cssVar("--chart-axis"))
      .text("Blue: County Emp | Teal: County Real Wage | Dashed: U.S. Emp");
  }

  /* ------------------------------------------------------------------------
     3. Interactive Event-Study Explorer
     ------------------------------------------------------------------------ */
  function initEventStudy() {
    const outSel = document.getElementById("es-outcome");
    const specSel = document.getElementById("es-spec");
    if (!outSel || !specSel) return;

    function syncControls() {
      const isEmp = outSel.value === "log_emp";
      specSel.disabled = !isEmp;
      if (!isEmp) specSel.value = "baseline";
      renderEventStudyChart();
    }

    outSel.addEventListener("change", syncControls);
    specSel.addEventListener("change", renderEventStudyChart);
    syncControls();
  }

  function renderEventStudyChart() {
    const cd = state.chartData;
    const container = document.getElementById("es-chart");
    const metaEl = document.getElementById("es-meta");
    if (!cd || !container || typeof d3 === "undefined") return;
    container.innerHTML = "";

    const outcome = document.getElementById("es-outcome").value;
    const spec = document.getElementById("es-spec").value;
    const esMap = cd.event_studies;

    let curves = [];
    if (outcome === "log_real_wage") {
      curves = [{ label: "Log Real Weekly Wage", data: esMap.log_real_wage_baseline, color: cssVar("--chart-secondary") }];
    } else if (outcome === "log_estabs") {
      curves = [{ label: "Log Establishments", data: esMap.log_estabs_baseline, color: cssVar("--chart-tertiary") }];
    } else if (spec === "metro_compare") {
      curves = [
        { label: "Metro Counties", data: esMap.log_emp_metro, color: cssVar("--chart-primary") },
        { label: "Non-Metro Counties", data: esMap.log_emp_nonmetro, color: cssVar("--chart-tertiary") },
      ];
    } else {
      const keyMap = {
        baseline: "log_emp_baseline",
        state_cluster: "log_emp_state_cluster",
        weighted: "log_emp_weighted",
        controls: "log_emp_controls",
        naics72: "log_emp_naics72",
        trimmed: "log_emp_trimmed",
      };
      const esObj = esMap[keyMap[spec] || "log_emp_baseline"];
      curves = [{ label: "Log Employment", data: esObj, color: cssVar("--chart-primary") }];
    }

    const quarters = cd.quarters;
    const width = 820;
    const height = 340;
    const margin = { top: 20, right: 24, bottom: 48, left: 60 };
    const iw = width - margin.left - margin.right;
    const ih = height - margin.top - margin.bottom;

    const allPts = curves.flatMap((c) => c.data.series);
    const minY = Math.min(-0.02, d3.min(allPts, (d) => d.ci_low) ?? -0.05);
    const maxY = Math.max(0.02, d3.max(allPts, (d) => d.ci_high) ?? 0.05);
    const pad = (maxY - minY) * 0.1;

    const x = d3.scalePoint().domain(quarters).range([0, iw]);
    const y = d3.scaleLinear().domain([minY - pad, maxY + pad]).nice().range([ih, 0]);

    const svg = d3
      .select(container)
      .append("svg")
      .attr("viewBox", `0 0 ${width} ${height}`);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

    g.append("g")
      .call(d3.axisLeft(y).ticks(6).tickSize(-iw).tickFormat(""))
      .call((gg) => gg.selectAll("line").attr("stroke", cssVar("--chart-grid")).attr("stroke-dasharray", "3,3"))
      .call((gg) => gg.select(".domain").remove());

    g.append("line")
      .attr("x1", 0)
      .attr("x2", iw)
      .attr("y1", y(0))
      .attr("y2", y(0))
      .attr("stroke", cssVar("--chart-axis"))
      .attr("stroke-dasharray", "5,4");

    if (quarters.includes(cd.ref_yq)) {
      const rx = x(cd.ref_yq);
      g.append("line")
        .attr("x1", rx)
        .attr("x2", rx)
        .attr("y1", 0)
        .attr("y2", ih)
        .attr("stroke", cssVar("--chart-neutral"))
        .attr("stroke-dasharray", "3,3");
    }

    const areaGen = d3
      .area()
      .x((d) => x(d.yq))
      .y0((d) => y(d.ci_low))
      .y1((d) => y(d.ci_high));

    const lineGen = d3
      .line()
      .x((d) => x(d.yq))
      .y((d) => y(d.coef));

    curves.forEach((curve) => {
      g.append("path")
        .datum(curve.data.series)
        .attr("fill", curve.color)
        .attr("fill-opacity", 0.16)
        .attr("d", areaGen);

      g.append("path")
        .datum(curve.data.series)
        .attr("fill", "none")
        .attr("stroke", curve.color)
        .attr("stroke-width", 2.2)
        .attr("d", lineGen);

      g.selectAll(`.dot-${curve.label.replace(/\W+/g, "")}`)
        .data(curve.data.series)
        .join("circle")
        .attr("cx", (d) => x(d.yq))
        .attr("cy", (d) => y(d.coef))
        .attr("r", 3.5)
        .attr("fill", curve.color)
        .style("cursor", "pointer")
        .on("mousemove", (event, d) => {
          showTooltip(
            event,
            `<strong>${curve.label} &bull; ${d.yq}</strong><br>` +
              `Coef: <strong>${formatValue(d.coef, "coef")}</strong><br>` +
              `SE: ${formatValue(d.se, "se")} | p = ${formatValue(d.p, "pval")}<br>` +
              `95% CI: [${formatValue(d.ci_low, "coef")}, ${formatValue(d.ci_high, "coef")}]`
          );
        })
        .on("mouseleave", hideTooltip);
    });

    const tickQ = quarters.filter((q) => q.endsWith("Q1"));
    g.append("g")
      .attr("transform", `translate(0,${ih})`)
      .call(d3.axisBottom(x).tickValues(tickQ))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--chart-axis")).attr("font-size", "11px"));

    g.append("g")
      .call(d3.axisLeft(y).ticks(6))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--chart-axis")).attr("font-size", "11px"))
      .call((gg) => gg.select(".domain").remove());

    metaEl.innerHTML = curves
      .map(
        (c) =>
          `<span><strong>${c.label}:</strong> Pre-trend Wald p = <code>${formatValue(
            c.data.pretrend_p,
            "pval"
          )}</code> &bull; N = ${formatValue(c.data.nobs, "int")} &bull; Within R² = ${formatValue(
            c.data.r2_within,
            "coef"
          )}</span>`
      )
      .join("");
  }

  /* ------------------------------------------------------------------------
     4. Forest Plot (Heterogeneity & Robustness) & State Summary Table
     ------------------------------------------------------------------------ */
  function initForestPlot() {
    const btns = document.querySelectorAll("[data-horizon]");
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        btns.forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.forestHorizon = btn.getAttribute("data-horizon") || "acute";
        renderForestChart();
      });
    });
    renderForestChart();
  }

  function renderForestChart() {
    const cd = state.chartData;
    const container = document.getElementById("forest-chart");
    if (!cd || !container || typeof d3 === "undefined") return;
    container.innerHTML = "";

    const hKey = state.forestHorizon;
    const het = cd.heterogeneity;
    const rows = [
      ...cd.robustness.map((r) => ({ label: r.label, group: "Robustness", stat: r[hKey] })),
      { label: "Subgroup: Metro (RUCC 1–3)", group: "Heterogeneity", stat: het.metro_emp[hKey] },
      { label: "Subgroup: Non-Metro (RUCC 4–9)", group: "Heterogeneity", stat: het.nonmetro_emp[hKey] },
      { label: "Subgroup: High Remote (NAICS 54)", group: "Heterogeneity", stat: het.high_remote_emp[hKey] },
      { label: "Subgroup: Low Remote (NAICS 54)", group: "Heterogeneity", stat: het.low_remote_emp[hKey] },
      { label: "Subgroup: High Baseline Wage", group: "Heterogeneity", stat: het.high_wage_emp[hKey] },
      { label: "Subgroup: Low Baseline Wage", group: "Heterogeneity", stat: het.low_wage_emp[hKey] },
    ].filter((r) => r.stat && r.stat.coef !== null);

    const width = 820;
    const rowH = 29;
    const margin = { top: 18, right: 32, bottom: 38, left: 295 };
    const height = margin.top + margin.bottom + rows.length * rowH;
    const iw = width - margin.left - margin.right;
    const ih = height - margin.top - margin.bottom;

    const minX = Math.min(-0.02, d3.min(rows, (r) => r.stat.ci_low) ?? -0.05);
    const maxX = Math.max(0.02, d3.max(rows, (r) => r.stat.ci_high) ?? 0.05);
    const pad = (maxX - minX) * 0.12;

    const x = d3.scaleLinear().domain([minX - pad, maxX + pad]).nice().range([0, iw]);
    const y = d3.scaleBand().domain(rows.map((r) => r.label)).range([0, ih]).padding(0.2);

    const svg = d3
      .select(container)
      .append("svg")
      .attr("viewBox", `0 0 ${width} ${height}`);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

    g.append("line")
      .attr("x1", x(0))
      .attr("x2", x(0))
      .attr("y1", 0)
      .attr("y2", ih)
      .attr("stroke", cssVar("--chart-axis"))
      .attr("stroke-dasharray", "4,4");

    rows.forEach((r) => {
      const cy = y(r.label) + y.bandwidth() / 2;
      const color =
        r.group === "Heterogeneity" ? cssVar("--chart-secondary") : cssVar("--chart-primary");

      g.append("line")
        .attr("x1", x(r.stat.ci_low))
        .attr("x2", x(r.stat.ci_high))
        .attr("y1", cy)
        .attr("y2", cy)
        .attr("stroke", color)
        .attr("stroke-width", 2);

      g.append("circle")
        .attr("cx", x(r.stat.coef))
        .attr("cy", cy)
        .attr("r", 4.5)
        .attr("fill", color)
        .style("cursor", "pointer")
        .on("mousemove", (event) => {
          showTooltip(
            event,
            `<strong>${r.label}</strong><br>` +
              `Coef: <strong>${formatValue(r.stat.coef, "coef")}</strong><br>` +
              `SE: ${formatValue(r.stat.se, "se")} | p = ${formatValue(r.stat.p, "pval")}<br>` +
              `95% CI: [${formatValue(r.stat.ci_low, "coef")}, ${formatValue(r.stat.ci_high, "coef")}]`
          );
        })
        .on("mouseleave", hideTooltip);
    });

    g.append("g")
      .attr("transform", `translate(0,${ih})`)
      .call(d3.axisBottom(x).ticks(6))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--chart-axis")).attr("font-size", "11px"));

    g.append("g")
      .call(d3.axisLeft(y).tickSize(0))
      .call((gg) => gg.selectAll("text").attr("fill", cssVar("--color-text")).attr("font-size", "11.5px"))
      .call((gg) => gg.select(".domain").remove());
  }

  function populateStateTable() {
    const tbody = document.querySelector("#state-summary-table tbody");
    const cd = state.chartData;
    if (!tbody || !cd || !cd.state_summary) return;
    tbody.innerHTML = cd.state_summary
      .map(
        (st) => `<tr>
          <td>${st.state_name} (${st.state_abbr})</td>
          <td class="num">${st.n_counties ? formatValue(st.n_counties, "int") : "CT excluded"}</td>
          <td class="num">${st.mean_hc_pct !== null ? formatValue(st.mean_hc_pct, "pct") : "&mdash;"}</td>
          <td class="num">${formatValue(st.emp_pct_vs_2019, "signed_pct")}</td>
          <td class="num">${formatValue(st.wage_pct_vs_2019, "signed_pct")}</td>
          <td class="num">${formatValue(st.estabs_pct_vs_2019, "signed_pct")}</td>
        </tr>`
      )
      .join("");
  }

  function redrawAllVisuals() {
    renderSectorChart();
    renderEventStudyChart();
    renderForestChart();
    if (state.topo) {
      drawMapSvg();
      updateMapColors();
      if (state.selectedState !== "ALL") zoomToState(state.selectedState);
      if (state.selectedFips) selectCounty(state.selectedFips);
    }
  }

  /* ------------------------------------------------------------------------
     Bootstrap
     ------------------------------------------------------------------------ */
  async function boot() {
    initThemeToggle();
    try {
      const [resResp, chartResp, mapResp] = await Promise.all([
        fetch("data/results.json"),
        fetch("data/chart_data.json"),
        fetch("data/county_map_data.json"),
      ]);
      if (!resResp.ok || !chartResp.ok || !mapResp.ok) {
        throw new Error("Missing exported JSON files in data/.");
      }
      state.results = await resResp.json();
      state.chartData = await chartResp.json();
      state.mapData = await mapResp.json();

      hydrateResults(state.results);
      initSectorExplorer();
      initEventStudy();
      initForestPlot();
      populateStateTable();
      initCountyMap();
    } catch (err) {
      const isFileProto = window.location.protocol === "file:";
      showBanner(
        isFileProto
          ? "Preview via a local server so browser fetch() can read data/results.json: run `python -m http.server 8000` in the site repo root and open http://localhost:8000/county-pandemic-recovery/."
          : `Data files not yet generated (${err.message}). Run \`python run_all.py\` first to populate data/results.json and interactive charts.`
      );
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
