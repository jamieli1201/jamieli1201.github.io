/* Explainable landscape & night-sky weather scoring from key-free Open-Meteo Forecast & Air Quality APIs. */
(function (root) {
  "use strict";

  const FORECAST_CACHE_KEY = "lsl_weather_cache_v1";
  const WEIGHTS_KEY = "lsl_weather_weights_v1";

  const DEFAULT_WEIGHTS = {
    landscape: {
      alpenglowCloud: 35,
      clearLowCloud: 25,
      visibility: 15,
      lowWind: 15,
      dryNoPrecip: 10
    },
    astro: {
      clearTotalCloud: 45,
      aodTransparency: 20,
      lowWind: 15,
      dryNoPrecip: 15,
      visibility: 5
    }
  };

  function loadWeights() {
    try {
      const raw = JSON.parse(localStorage.getItem(WEIGHTS_KEY) || "null");
      if (raw && raw.landscape && raw.astro) return raw;
    } catch (e) {}
    return JSON.parse(JSON.stringify(DEFAULT_WEIGHTS));
  }

  function saveWeights(w) {
    try { localStorage.setItem(WEIGHTS_KEY, JSON.stringify(w)); } catch (e) {}
  }

  function cacheKey(lat, lon) {
    return `${Number(lat).toFixed(2)},${Number(lon).toFixed(2)}`;
  }

  function getCachedForecast(lat, lon) {
    try {
      const db = JSON.parse(localStorage.getItem(FORECAST_CACHE_KEY) || "{}");
      return db[cacheKey(lat, lon)] || null;
    } catch (e) { return null; }
  }

  async function fetchForecast(lat, lon, days) {
    const fcDays = Math.max(1, Math.min(7, days || 3));
    const fcUrl =
      `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}` +
      `&hourly=cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,visibility,wind_speed_10m,precipitation,temperature_2m` +
      `&forecast_days=${fcDays}&timezone=UTC`;
    const aqUrl =
      `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${lat}&longitude=${lon}` +
      `&hourly=aerosol_optical_depth,dust&forecast_days=${fcDays}&timezone=UTC`;

    const fcResp = await fetch(fcUrl);
    if (!fcResp.ok) throw new Error(`Open-Meteo Forecast HTTP ${fcResp.status}`);
    const fc = await fcResp.json();

    let aq = null;
    try {
      const aqResp = await fetch(aqUrl);
      if (aqResp.ok) aq = await aqResp.json();
    } catch (e) {
      aq = null;
    }

    const h = fc.hourly || {};
    const times = h.time || [];
    const aqH = (aq && aq.hourly) || {};
    const aqMap = {};
    if (Array.isArray(aqH.time)) {
      for (let i = 0; i < aqH.time.length; i++) {
        aqMap[aqH.time[i]] = {
          aod: aqH.aerosol_optical_depth ? aqH.aerosol_optical_depth[i] : null,
          dust: aqH.dust ? aqH.dust[i] : null
        };
      }
    }

    const rows = times.map((t, i) => {
      const aqi = aqMap[t] || {};
      return {
        timeUtcIso: t + ":00Z",
        cloudTotal: h.cloud_cover[i],
        cloudLow: h.cloud_cover_low[i],
        cloudMid: h.cloud_cover_mid[i],
        cloudHigh: h.cloud_cover_high[i],
        visibilityM: h.visibility[i],
        windKmh: h.wind_speed_10m[i],
        precipMm: h.precipitation[i],
        tempC: h.temperature_2m[i],
        aod: aqi.aod != null ? aqi.aod : null,
        dustUgM3: aqi.dust != null ? aqi.dust : null
      };
    });

    const bundle = {
      lat: Number(lat),
      lon: Number(lon),
      elevationM: fc.elevation,
      fetchedAtIso: new Date().toISOString(),
      source: aq ? "Open-Meteo Forecast + CAMS Air Quality" : "Open-Meteo Forecast",
      hourly: rows
    };

    try {
      const db = JSON.parse(localStorage.getItem(FORECAST_CACHE_KEY) || "{}");
      db[cacheKey(lat, lon)] = bundle;
      localStorage.setItem(FORECAST_CACHE_KEY, JSON.stringify(db));
    } catch (e) {}

    return bundle;
  }

  function clamp01(v) { return Math.max(0, Math.min(1, v)); }

  function scoreHourLandscape(row, w) {
    // Reward wispy mid/high clouds (ideal peak ~45%) + clear low layer (<15%) for golden-hour alpenglow
    const mh = Math.min(100, Math.max(row.cloudHigh || 0, row.cloudMid || 0));
    const alpenglowFactor = mh <= 45 ? clamp01(0.4 + 0.6 * (mh / 45)) : clamp01(1.0 - (mh - 45) / 65);
    const lowClearFactor = clamp01(1.0 - (row.cloudLow || 0) / 80);
    const visFactor = clamp01(((row.visibilityM || 20000) - 2000) / 28000);
    const windFactor = clamp01(1.0 - Math.max(0, (row.windKmh || 0) - 8) / 42);
    const dryFactor = (row.precipMm || 0) <= 0.05 ? 1.0 : clamp01(1.0 - row.precipMm / 1.5);

    const factors = [
      { key: "alpenglowCloud", label: "Mid/high cloud canvas", val: `${Math.round(row.cloudMid)}% mid / ${Math.round(row.cloudHigh)}% high`, norm: alpenglowFactor, weight: w.alpenglowCloud },
      { key: "clearLowCloud", label: "Clear low horizon", val: `${Math.round(row.cloudLow)}% low`, norm: lowClearFactor, weight: w.clearLowCloud },
      { key: "visibility", label: "Air visibility", val: `${((row.visibilityM || 0) / 1000).toFixed(1)} km`, norm: visFactor, weight: w.visibility },
      { key: "lowWind", label: "Tripod wind stability", val: `${Math.round(row.windKmh)} km/h`, norm: windFactor, weight: w.lowWind },
      { key: "dryNoPrecip", label: "Dry conditions", val: `${Number(row.precipMm || 0).toFixed(1)} mm/h`, norm: dryFactor, weight: w.dryNoPrecip }
    ];
    return finalizeScore(factors, row);
  }

  function scoreHourAstro(row, w) {
    // Astro rewards near-zero cloud across all layers, low AOD/dust, steady tripod wind, and dry air
    const clearCloudFactor = clamp01(1.0 - Math.max(row.cloudTotal || 0, (row.cloudHigh || 0) * 0.7) / 60);
    const aodVal = row.aod != null ? row.aod : 0.12;
    const aodFactor = clamp01(1.0 - Math.max(0, aodVal - 0.05) / 0.55);
    const windFactor = clamp01(1.0 - Math.max(0, (row.windKmh || 0) - 6) / 35);
    const dryFactor = (row.precipMm || 0) <= 0.01 ? 1.0 : 0.0;
    const visFactor = clamp01(((row.visibilityM || 20000) - 5000) / 30000);

    const factors = [
      { key: "clearTotalCloud", label: "Sky clearness", val: `${Math.round(row.cloudTotal)}% cloud`, norm: clearCloudFactor, weight: w.clearTotalCloud },
      { key: "aodTransparency", label: "Aerosol / dust clarity", val: row.aod != null ? `AOD ${row.aod.toFixed(2)} (${Math.round(row.dustUgM3 || 0)} ug/m3)` : "AOD N/A (neutral)", norm: aodFactor, weight: w.aodTransparency },
      { key: "lowWind", label: "Tracker / tripod wind", val: `${Math.round(row.windKmh)} km/h`, norm: windFactor, weight: w.lowWind },
      { key: "dryNoPrecip", label: "Zero precipitation", val: `${Number(row.precipMm || 0).toFixed(1)} mm/h`, norm: dryFactor, weight: w.dryNoPrecip },
      { key: "visibility", label: "Visibility", val: `${((row.visibilityM || 0) / 1000).toFixed(1)} km`, norm: visFactor, weight: w.visibility }
    ];
    return finalizeScore(factors, row);
  }

  function finalizeScore(factors, row) {
    let totalW = 0, weightedSum = 0;
    const breakdown = factors.map((f) => {
      totalW += f.weight;
      weightedSum += f.norm * f.weight;
      return { key: f.key, label: f.label, val: f.val, pts: Number((f.norm * f.weight).toFixed(1)), maxPts: f.weight };
    });
    const score = totalW > 0 ? Math.round((weightedSum / totalW) * 100) : 0;
    const alerts = [];
    if (row.tempC != null && row.tempC <= -5) {
      alerts.push(`Cold ${row.tempC.toFixed(0)}°C: keep spare NP-FZ100 batteries inside jacket`);
    }
    if ((row.windKmh || 0) >= 35) {
      alerts.push(`High wind ${Math.round(row.windKmh)} km/h: weight tripod, skip long-tele panos`);
    }
    if ((row.precipMm || 0) > 0.1) {
      alerts.push(`Precipitation ${row.precipMm.toFixed(1)} mm/h expected`);
    }
    return { score, breakdown, alerts };
  }

  const API = {
    DEFAULT_WEIGHTS,
    loadWeights,
    saveWeights,
    fetchForecast,
    getCachedForecast,
    scoreHourLandscape,
    scoreHourAstro
  };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  root.LSL_WEATHER = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
