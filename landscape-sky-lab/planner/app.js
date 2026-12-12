/* Landscape & Night-Sky Lab — Field Planner PWA Controller */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const A = window.LSL_ASTRO;
  const H = window.LSL_HORIZON;
  const W = window.LSL_WEATHER;
  const T = window.LSL_TRIP;

  const THEME_KEY = "lsl_theme";
  let spots = T.loadSpots();
  let activeSpotId = spots[0] ? spots[0].id : null;
  let weights = W.loadWeights();
  let currentTab = "sky";
  let currentHorizon = null;
  let currentForecast = null;

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem(THEME_KEY, theme); } catch (e) {}
    document.querySelectorAll(".theme-switch button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.themeBtn === theme));
    });
    renderAllCanvases();
  }

  function getObserver() {
    return {
      name: $("inp-name").value.trim() || "Custom Point",
      lat: parseFloat($("inp-lat").value) || 0,
      lon: parseFloat($("inp-lon").value) || 0,
      elevationM: parseFloat($("inp-elev").value) || 0,
      relHorizonM: parseFloat($("inp-rel-elev").value) || 0,
      tempC: parseFloat($("inp-temp").value),
      tzOffset: parseFloat($("inp-tz").value) || 0
    };
  }

  function fmtLocalTime(isoUtc, tzHours) {
    if (!isoUtc) return "—";
    const ms = new Date(isoUtc).getTime() + tzHours * 3600000;
    const d = new Date(ms);
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return `${hh}:${mm}`;
  }

  function fmtAz(deg) {
    const dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
    const d = ((deg % 360) + 360) % 360;
    return `${d.toFixed(1)}° (${dirs[Math.round(d / 22.5) % 16]})`;
  }

  function fmtClock(hr) {
    const h = Math.floor(hr);
    const m = Math.round((hr - h) * 60);
    const hh = h === 0 ? 12 : (m === 60 ? (h % 12) + 1 : h);
    const mm = m === 60 ? 0 : m;
    return `${hh}:${String(mm).padStart(2, "0")}`;
  }

  function renderSpotSelect() {
    const sel = $("spot-select");
    sel.innerHTML = spots.map((s) => `<option value="${s.id}" ${s.id === activeSpotId ? "selected" : ""}>${s.name} (${s.elevationM} m)</option>`).join("");
  }

  function loadSpotIntoInputs(spot) {
    if (!spot) return;
    $("inp-name").value = spot.name;
    $("inp-lat").value = spot.lat;
    $("inp-lon").value = spot.lon;
    $("inp-elev").value = spot.elevationM;
    $("inp-rel-elev").value = spot.relHorizonM != null ? spot.relHorizonM : Math.min(spot.elevationM, 800);
    $("inp-tz").value = spot.tzOffset != null ? spot.tzOffset : Math.round(spot.lon / 15);
    currentHorizon = H.getCachedHorizon(spot.lat, spot.lon);
    currentForecast = W.getCachedForecast(spot.lat, spot.lon);
  }

  let lastSummary = null;

  function computeAndRender() {
    const obs = getObserver();
    const dateStr = $("inp-date").value || new Date().toISOString().slice(0, 10);
    const timeStr = $("inp-time").value || "22:00";
    const [hh, mm] = timeStr.split(":").map(Number);
    const parts = dateStr.split("-").map(Number);
    const instantMs = Date.UTC(parts[0], parts[1] - 1, parts[2], hh || 0, mm || 0, 0) - obs.tzOffset * 3600000;
    const instantDate = new Date(instantMs);

    const terrainFn = H.buildInterpolator(currentHorizon);
    const summary = A.computeDaySummary(dateStr, obs.tzOffset, obs, terrainFn);
    lastSummary = summary;
    const nowState = A.computeSkyState(instantDate, obs);

    // Status pills
    $("pill-pressure").textContent = `${nowState.pressureHpa.toFixed(0)} hPa · Dip ${nowState.horizonDipDeg.toFixed(2)}°`;
    if (summary.polarStatus === "polar_day") $("pill-polar").textContent = "Polar Day (24h Sun)";
    else if (summary.polarStatus === "polar_night") $("pill-polar").textContent = "Polar Night (No Sunrise)";
    else $("pill-polar").textContent = "Normal Day/Night Cycle";

    // Sun & Twilights
    const tRises = summary.terrainSunEvents.filter((e) => e.direction === "rise");
    const tSets = summary.terrainSunEvents.filter((e) => e.direction === "set");
    const fRises = summary.sunEvents.filter((e) => e.direction === "rise");
    const fSets = summary.sunEvents.filter((e) => e.direction === "set");

    $("out-sunrise").innerHTML = tRises[0]
      ? `${fmtLocalTime(tRises[0].isoUtc, obs.tzOffset)} <small>${fmtAz(tRises[0].state.sun.azimuthDeg)}${fRises[0] && currentHorizon ? ` · flat ${fmtLocalTime(fRises[0].isoUtc, obs.tzOffset)}` : ""}</small>`
      : (summary.polarStatus === "polar_day" ? "No sunset (Polar Day)" : "No sunrise");
    $("out-sunset").innerHTML = tSets[0]
      ? `${fmtLocalTime(tSets[0].isoUtc, obs.tzOffset)} <small>${fmtAz(tSets[0].state.sun.azimuthDeg)}${fSets[0] && currentHorizon ? ` · flat ${fmtLocalTime(fSets[0].isoUtc, obs.tzOffset)}` : ""}</small>`
      : (summary.polarStatus === "polar_day" ? "No sunset" : "No sunset");

    const civilR = summary.civilTwilight.find((e) => e.direction === "rise");
    const civilS = summary.civilTwilight.find((e) => e.direction === "set");
    const astroR = summary.astronomicalTwilight.find((e) => e.direction === "rise");
    const astroS = summary.astronomicalTwilight.find((e) => e.direction === "set");

    $("out-twilight").innerHTML =
      `AM Civil ${civilR ? fmtLocalTime(civilR.isoUtc, obs.tzOffset) : "—"} · PM Civil ${civilS ? fmtLocalTime(civilS.isoUtc, obs.tzOffset) : "—"}` +
      `<small>Astro dark: ${astroS ? fmtLocalTime(astroS.isoUtc, obs.tzOffset) : "—"} → ${astroR ? fmtLocalTime(astroR.isoUtc, obs.tzOffset) : "—"}</small>`;

    const ghTop = summary.goldenHourBounds.top6deg;
    const ghBot = summary.goldenHourBounds.bottomNeg4deg;
    const mGoldStart = ghBot.find((e) => e.direction === "rise");
    const mGoldEnd = ghTop.find((e) => e.direction === "rise");
    const eGoldStart = ghTop.find((e) => e.direction === "set");
    const eGoldEnd = ghBot.find((e) => e.direction === "set");
    $("out-golden").innerHTML =
      `AM ${mGoldStart ? fmtLocalTime(mGoldStart.isoUtc, obs.tzOffset) : "—"}–${mGoldEnd ? fmtLocalTime(mGoldEnd.isoUtc, obs.tzOffset) : "—"}<br>` +
      `PM ${eGoldStart ? fmtLocalTime(eGoldStart.isoUtc, obs.tzOffset) : "—"}–${eGoldEnd ? fmtLocalTime(eGoldEnd.isoUtc, obs.tzOffset) : "—"}`;

    // Moon & Milky Way & Polaris
    const mRises = summary.moonEvents.filter((e) => e.direction === "rise");
    const mSets = summary.moonEvents.filter((e) => e.direction === "set");
    $("out-moon").innerHTML =
      `${nowState.moon.illuminationPct.toFixed(0)}% ${nowState.moon.waxing ? "Waxing" : "Waning"}` +
      `<small>Rise ${mRises[0] ? fmtLocalTime(mRises[0].isoUtc, obs.tzOffset) : "—"} · Set ${mSets[0] ? fmtLocalTime(mSets[0].isoUtc, obs.tzOffset) : "—"} · Now Alt ${nowState.moon.altitudeAppDeg.toFixed(1)}°</small>`;

    const mw = summary.milkyWay;
    $("out-mw").innerHTML = mw.visibleMinutes > 0
      ? `${fmtLocalTime(mw.windowStartIso, obs.tzOffset)} – ${fmtLocalTime(mw.windowEndIso, obs.tzOffset)} (${mw.visibleMinutes} min)` +
        `<small>Peak Core ${mw.peakCoreAltDeg ? mw.peakCoreAltDeg.toFixed(1) : "—"}° @ ${fmtAz(mw.peakCoreAzDeg || 0)} · Moon sep ${mw.moonSepAtPeakDeg ? mw.moonSepAtPeakDeg.toFixed(0) : "—"}° (${mw.moonIllumAtPeakPct ? mw.moonIllumAtPeakPct.toFixed(0) : 0}%)</small>`
      : `Not visible <small>Core stays low or sky never reaches astronomical twilight</small>`;

    $("out-polaris").innerHTML =
      `Alt ${nowState.polaris.altitudeAppDeg.toFixed(2)}° · ${fmtAz(nowState.polaris.azimuthDeg)}` +
      `<small>${nowState.polaris.name} · Clock ${fmtClock(nowState.polaris.clockHour)} o'clock</small>`;

    const focalMm = parseFloat($("inp-focal").value) || 24;
    const pitchUm = parseFloat($("inp-pitch").value) || 3.76;
    const trails = A.starTrailRules(focalMm, pitchUm, -29.0);
    $("out-exposure").innerHTML =
      `NPF ${trails.npfF28Sec}s · 300-rule ${trails.rule300Sec}s` +
      `<small>500-rule ${trails.rule500Sec}s (at ${focalMm} mm, ${pitchUm} um pitch) · Drift ${trails.driftArcsecPerSec}"/s</small>`;

    renderHorizonStatus(obs);
    renderWeatherPanel(obs, dateStr, instantDate);
    renderAllCanvases(nowState, summary);
  }

  function renderHorizonStatus(obs) {
    const banner = $("horizon-status");
    if (currentHorizon) {
      const maxM = Math.max(...currentHorizon.anglesDeg);
      const maxIdx = currentHorizon.anglesDeg.indexOf(maxM);
      const maxAz = maxIdx * currentHorizon.azStep;
      banner.className = "status-banner ok";
      banner.innerHTML =
        `<strong>Terrain mask cached</strong> (${currentHorizon.source}, DEM ${currentHorizon.demElevationM} m, ` +
        `peak ridge ${maxM.toFixed(1)}° @ Az ${maxAz}°, saved ${currentHorizon.fetchedAtIso.slice(0, 16).replace("T", " ")} UTC).`;
    } else {
      banner.className = "status-banner warn";
      banner.innerHTML =
        `<strong>Terrain mask unavailable offline</strong> (not cached for ${obs.lat.toFixed(2)}, ${obs.lon.toFixed(2)}). ` +
        `Using geometric dip (${A.horizonDipDeg(obs.relHorizonM).toFixed(2)}°) until fetched online.`;
    }
  }

  function renderWeatherPanel(obs, dateStr, instantDate) {
    const banner = $("weather-status");
    const list = $("weather-hours");
    const mode = $("weather-mode").value;
    if (!currentForecast || !currentForecast.hourly || currentForecast.hourly.length === 0) {
      banner.className = "status-banner warn";
      banner.innerHTML = `<strong>No cached forecast for this point.</strong> Connect once before heading into no-signal areas to cache 3-day hourly light & astro transparency scores.`;
      list.innerHTML = "";
      return;
    }

    const ageHrs = (Date.now() - new Date(currentForecast.fetchedAtIso).getTime()) / 3600000;
    banner.className = ageHrs > 12 ? "status-banner warn" : "status-banner ok";
    banner.innerHTML =
      `<strong>${navigator.onLine ? "Forecast ready" : "Offline (cached forecast)"}</strong> · ${currentForecast.source} · ` +
      `Fetched ${currentForecast.fetchedAtIso.slice(0, 16).replace("T", " ")} UTC (${ageHrs.toFixed(1)}h ago).`;

    // Show best 18 hours from requested date window
    const targetMs = instantDate.getTime() - 6 * 3600000;
    const rows = currentForecast.hourly.filter((r) => new Date(r.timeUtcIso).getTime() >= targetMs).slice(0, 18);
    const displayRows = rows.length > 0 ? rows : currentForecast.hourly.slice(0, 18);

    list.innerHTML = displayRows.map((row) => {
      const res = mode === "astro" ? W.scoreHourAstro(row, weights.astro) : W.scoreHourLandscape(row, weights.landscape);
      const localLbl = fmtLocalTime(row.timeUtcIso, obs.tzOffset);
      const dayLbl = new Date(new Date(row.timeUtcIso).getTime() + obs.tzOffset * 3600000).toISOString().slice(5, 10);
      const cls = res.score >= 72 ? "badge-ok" : (res.score >= 45 ? "badge-astro" : "badge-warn");
      const bars = res.breakdown.map((b) => `<div class="w-factor"><span>${b.label} (${b.val})</span><span>${b.pts}/${b.maxPts}</span></div>`).join("");
      const alerts = res.alerts.map((a) => `<div class="w-alert">${a}</div>`).join("");
      return `<div class="w-hour">
        <div class="w-head">
          <div><strong>${dayLbl} ${localLbl}</strong> · ${row.tempC != null ? row.tempC.toFixed(0) + "°C" : ""}</div>
          <span class="chip ${cls}">${res.score}/100</span>
        </div>
        <div class="w-factors">${bars}</div>
        ${alerts}
      </div>`;
    }).join("");
  }

  function renderAllCanvases(nowState, summary) {
    if (!summary) summary = lastSummary;
    if (!summary) return;
    drawPolarHorizonCanvas(nowState, summary);
    drawElevationCurveCanvas(summary);
  }

  function getCss(varName) {
    return getComputedStyle(document.documentElement).getPropertyValue(varName).trim() || "#888";
  }

  function drawPolarHorizonCanvas(nowState, summary) {
    const canvas = $("cv-polar");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const size = Math.min(canvas.parentElement.clientWidth || 340, 380);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    canvas.style.width = size + "px";
    canvas.style.height = size + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const cx = size / 2, cy = size / 2, R = size * 0.40;
    const ink = getCss("--ink"), muted = getCss("--muted"), rule = getCss("--rule"), accent = getCss("--accent"), gold = getCss("--gold"), astro = getCss("--astro");
    ctx.clearRect(0, 0, size, size);

    // Elevation rings: 0°, 30°, 60°
    ctx.strokeStyle = rule;
    ctx.lineWidth = 1;
    [1.0, 2/3, 1/3].forEach((frac) => {
      ctx.beginPath();
      ctx.arc(cx, cy, R * frac, 0, Math.PI * 2);
      ctx.stroke();
    });

    // Cardinals
    ctx.fillStyle = muted;
    ctx.font = "600 12px " + getCss("--sans");
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    [["N", 0], ["E", 90], ["S", 180], ["W", 270]].forEach(([lbl, az]) => {
      const a = (az - 90) * Math.PI / 180;
      ctx.fillText(lbl, cx + (R + 15) * Math.cos(a), cy + (R + 15) * Math.sin(a));
    });

    // Terrain Horizon Polygon
    const terrFn = H.buildInterpolator(currentHorizon);
    if (terrFn) {
      ctx.beginPath();
      for (let az = 0; az <= 360; az += 5) {
        const alt = Math.max(0, Math.min(85, terrFn(az)));
        const r = R * (1 - alt / 90);
        const a = (az - 90) * Math.PI / 180;
        const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
        if (az === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = getCss("--warn-soft");
      ctx.globalAlpha = 0.55;
      ctx.fill();
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = getCss("--warn");
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Plot Sun path (above horizon) & Milky Way path
    const plotArc = (pts, color, dash) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      let pen = false;
      pts.forEach(([az, alt]) => {
        if (alt < -2) { pen = false; return; }
        const r = R * (1 - Math.max(0, Math.min(90, alt)) / 90);
        const a = (az - 90) * Math.PI / 180;
        const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
        if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };
    plotArc(summary.samples.map((s) => [s.sunAz, s.sunAlt]), gold);
    plotArc(summary.samples.map((s) => [s.gcAz, s.gcAlt]), astro, [4, 3]);

    // Current markers
    if (nowState) {
      const drawDot = (az, alt, color, label) => {
        if (alt < -5) return;
        const r = R * (1 - Math.max(0, Math.min(90, alt)) / 90);
        const a = (az - 90) * Math.PI / 180;
        const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = ink;
        ctx.font = "600 11px " + getCss("--sans");
        ctx.fillText(label, x + 12, y - 8);
      };
      drawDot(nowState.sun.azimuthDeg, nowState.sun.altitudeAppDeg, gold, "Sun");
      drawDot(nowState.moon.azimuthDeg, nowState.moon.altitudeAppDeg, accent, "Moon");
      drawDot(nowState.galacticCore.azimuthDeg, nowState.galacticCore.altitudeAppDeg, astro, "Core");
    }
  }

  function drawElevationCurveCanvas(summary) {
    const canvas = $("cv-curve");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const W_px = canvas.parentElement.clientWidth || 500;
    const H_px = 210;
    canvas.width = W_px * dpr;
    canvas.height = H_px * dpr;
    canvas.style.width = W_px + "px";
    canvas.style.height = H_px + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pad = { l: 34, r: 12, t: 14, b: 24 };
    const pw = W_px - pad.l - pad.r, ph = H_px - pad.t - pad.b;
    const yOf = (alt) => pad.t + ph * (1 - (alt + 45) / 135); // [-45, +90]

    ctx.clearRect(0, 0, W_px, H_px);
    ctx.strokeStyle = getCss("--rule");
    ctx.fillStyle = getCss("--muted");
    ctx.font = "11px " + getCss("--sans");
    [0, -18, 30, 60].forEach((deg) => {
      const y = yOf(deg);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillText(deg + "°", 4, y + 4);
    });

    const n = summary.samples.length;
    const drawSeries = (vals, color, dash) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = pad.l + (i / Math.max(1, n - 1)) * pw;
        const y = Math.max(pad.t, Math.min(pad.t + ph, yOf(v)));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };
    drawSeries(summary.samples.map((s) => s.sunAlt), getCss("--gold"));
    drawSeries(summary.samples.map((s) => s.moonAlt), getCss("--accent"));
    drawSeries(summary.samples.map((s) => s.gcAlt), getCss("--astro"), [5, 3]);

    // Hour ticks
    ctx.fillStyle = getCss("--muted");
    [0, 6, 12, 18, 24].forEach((h) => {
      const x = pad.l + (h / 24) * pw;
      ctx.fillText(`${String(h).padStart(2, "0")}:00`, Math.min(W_px - 34, Math.max(pad.l, x - 12)), H_px - 6);
    });
  }

  function renderTripList() {
    const el = $("trip-list");
    el.innerHTML = spots.map((s) => `
      <div class="trip-item ${s.id === activeSpotId ? "active" : ""}" data-spot-id="${s.id}">
        <div>
          <strong>${s.name}</strong>
          <div class="meta-line">${s.lat.toFixed(3)}, ${s.lon.toFixed(3)} · ${s.elevationM} m · UTC${s.tzOffset >= 0 ? "+" : ""}${s.tzOffset}</div>
          <div class="meta-line">${s.notes || ""}</div>
        </div>
        <div class="trip-actions">
          <button type="button" class="btn btn-sm" data-load="${s.id}">Load</button>
          <button type="button" class="btn btn-sm" data-del="${s.id}">Remove</button>
        </div>
      </div>
    `).join("");
    el.querySelectorAll("[data-load]").forEach((b) => {
      b.onclick = () => {
        activeSpotId = b.dataset.load;
        const sp = spots.find((x) => x.id === activeSpotId);
        loadSpotIntoInputs(sp);
        renderSpotSelect();
        renderTripList();
        computeAndRender();
      };
    });
    el.querySelectorAll("[data-del]").forEach((b) => {
      b.onclick = () => {
        spots = spots.filter((x) => x.id !== b.dataset.del);
        if (activeSpotId === b.dataset.del && spots[0]) activeSpotId = spots[0].id;
        T.saveSpots(spots);
        renderSpotSelect();
        renderTripList();
      };
    });
  }

  function renderWeightsEditor() {
    const mode = $("weather-mode").value;
    const cur = weights[mode];
    const el = $("weights-editor");
    el.innerHTML = Object.entries(cur).map(([k, v]) => `
      <label class="w-slider">
        <span>${k}: <strong>${v}</strong></span>
        <input type="range" min="0" max="60" value="${v}" data-wkey="${k}">
      </label>
    `).join("");
    el.querySelectorAll("input[data-wkey]").forEach((inp) => {
      inp.oninput = () => {
        weights[mode][inp.dataset.wkey] = Number(inp.value);
        W.saveWeights(weights);
        inp.previousElementSibling.querySelector("strong").textContent = inp.value;
        computeAndRender();
      };
    });
  }

  function downloadText(filename, content, mime) {
    const blob = new Blob([content], { type: mime || "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function switchTab(tabId) {
    currentTab = tabId;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.setAttribute("aria-selected", String(b.dataset.tab === tabId));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.hidden = p.id !== "panel-" + tabId;
    });
    if (tabId === "sky" || tabId === "horizon") renderAllCanvases();
  }

  function updateOfflineBadge(stateText, ok) {
    const pill = $("offline-badge");
    pill.textContent = stateText;
    pill.className = ok ? "chip badge-ok" : "chip badge-warn";
  }

  function init() {
    const savedTheme = (() => { try { return localStorage.getItem(THEME_KEY); } catch (e) { return null; } })() || "light";
    document.querySelectorAll(".theme-switch button").forEach((b) => {
      b.onclick = () => applyTheme(b.dataset.themeBtn);
    });

    const today = new Date().toISOString().slice(0, 10);
    $("inp-date").value = today;
    $("inp-time").value = "21:30";

    renderSpotSelect();
    if (spots[0]) loadSpotIntoInputs(spots[0]);
    renderTripList();
    renderWeightsEditor();

    $("spot-select").onchange = (e) => {
      activeSpotId = e.target.value;
      loadSpotIntoInputs(spots.find((s) => s.id === activeSpotId));
      renderTripList();
      computeAndRender();
    };

    ["inp-name", "inp-lat", "inp-lon", "inp-elev", "inp-rel-elev", "inp-temp", "inp-tz", "inp-date", "inp-time", "inp-focal", "inp-pitch"].forEach((id) => {
      $(id).addEventListener("input", computeAndRender);
    });

    $("weather-mode").onchange = () => {
      renderWeightsEditor();
      computeAndRender();
    };

    $("btn-fetch-horizon").onclick = async () => {
      const obs = getObserver();
      $("btn-fetch-horizon").disabled = true;
      $("btn-fetch-horizon").textContent = "Fetching 360° DEM...";
      try {
        currentHorizon = await H.fetchTerrainHorizon(obs.lat, obs.lon, obs.elevationM);
        computeAndRender();
      } catch (err) {
        $("horizon-status").className = "status-banner warn";
        $("horizon-status").textContent = `Horizon fetch failed (${err.message}). Keeping fallback/cached profile.`;
      } finally {
        $("btn-fetch-horizon").disabled = false;
        $("btn-fetch-horizon").textContent = "Fetch 360° Terrain Horizon";
      }
    };

    $("btn-fetch-weather").onclick = async () => {
      const obs = getObserver();
      $("btn-fetch-weather").disabled = true;
      $("btn-fetch-weather").textContent = "Fetching forecast...";
      try {
        currentForecast = await W.fetchForecast(obs.lat, obs.lon, 3);
        computeAndRender();
      } catch (err) {
        $("weather-status").className = "status-banner warn";
        $("weather-status").textContent = `Forecast fetch failed (${err.message}). Offline cache shown if available.`;
      } finally {
        $("btn-fetch-weather").disabled = false;
        $("btn-fetch-weather").textContent = "Fetch / Cache 3-Day Forecast";
      }
    };

    $("btn-save-spot").onclick = () => {
      const obs = getObserver();
      const idx = spots.findIndex((s) => s.id === activeSpotId);
      const entry = {
        id: "spot-" + Date.now(),
        name: obs.name,
        lat: obs.lat,
        lon: obs.lon,
        elevationM: Math.round(obs.elevationM),
        relHorizonM: Math.round(obs.relHorizonM),
        tzOffset: obs.tzOffset,
        notes: "Saved from planner"
      };
      if (idx >= 0 && spots[idx].name === obs.name) {
        entry.id = spots[idx].id;
        spots[idx] = entry;
      } else {
        spots.unshift(entry);
        activeSpotId = entry.id;
      }
      T.saveSpots(spots);
      renderSpotSelect();
      renderTripList();
    };

    $("btn-gps").onclick = () => {
      if (!navigator.geolocation) return;
      navigator.geolocation.getCurrentPosition((pos) => {
        $("inp-lat").value = pos.coords.latitude.toFixed(5);
        $("inp-lon").value = pos.coords.longitude.toFixed(5);
        if (pos.coords.altitude != null) $("inp-elev").value = Math.round(pos.coords.altitude);
        $("inp-name").value = "Current GPS";
        computeAndRender();
      });
    };

    $("btn-export-gpx").onclick = () => downloadText("tibet-trip-waypoints.gpx", T.exportGpx(spots), "application/gpx+xml");
    $("btn-export-ics").onclick = () => {
      if (!lastSummary) return;
      downloadText("shoot-windows.ics", T.exportIcs(getObserver(), lastSummary), "text/calendar");
    };
    $("inp-gpx-file").onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        const imported = T.parseGpx(await f.text());
        if (imported.length > 0) {
          spots = [...imported, ...spots];
          activeSpotId = imported[0].id;
          T.saveSpots(spots);
          renderSpotSelect();
          loadSpotIntoInputs(imported[0]);
          renderTripList();
          computeAndRender();
        }
      } catch (err) {
        alert("GPX import error: " + err.message);
      }
    };
    $("btn-print").onclick = () => window.print();

    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.onclick = () => switchTab(b.dataset.tab);
    });

    // Offline status & Service Worker registration
    if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
      navigator.serviceWorker.register("./sw.js").then((reg) => {
        if (reg.active || navigator.serviceWorker.controller) {
          updateOfflineBadge("Offline ready", true);
        } else {
          updateOfflineBadge("Caching offline...", true);
          navigator.serviceWorker.ready.then(() => updateOfflineBadge("Offline ready", true));
        }
      }).catch(() => updateOfflineBadge("Static offline mode (SW unsupported here)", false));
    } else {
      updateOfflineBadge(navigator.onLine ? "Online (serve via HTTPS for SW cache)" : "Offline", navigator.onLine);
    }
    window.addEventListener("online", () => computeAndRender());
    window.addEventListener("offline", () => {
      updateOfflineBadge("Offline (cached)", true);
      computeAndRender();
    });

    applyTheme(savedTheme);
    computeAndRender();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
