/* Terrain-aware 360° horizon mask from key-free Open-Meteo Elevation API with offline cache & graceful fallback. */
(function (root) {
  "use strict";

  const CACHE_KEY = "lsl_horizon_cache_v1";
  const DEG = Math.PI / 180;
  const RAD = 180 / Math.PI;
  const EARTH_R_M = 6371000.0;

  function cacheId(lat, lon) {
    return `${Number(lat).toFixed(2)},${Number(lon).toFixed(2)}`;
  }

  function loadCache() {
    try { return JSON.parse(localStorage.getItem(CACHE_KEY) || "{}"); } catch (e) { return {}; }
  }

  function saveCache(obj) {
    try { localStorage.setItem(CACHE_KEY, JSON.stringify(obj)); } catch (e) {}
  }

  function getCachedHorizon(lat, lon) {
    const db = loadCache();
    return db[cacheId(lat, lon)] || null;
  }

  function destinationPoint(latDeg, lonDeg, bearingDeg, distMeters) {
    const angular = distMeters / EARTH_R_M;
    const brng = bearingDeg * DEG;
    const lat1 = latDeg * DEG;
    const lon1 = lonDeg * DEG;
    const sinLat2 = Math.sin(lat1) * Math.cos(angular) + Math.cos(lat1) * Math.sin(angular) * Math.cos(brng);
    const lat2 = Math.asin(Math.max(-1, Math.min(1, sinLat2)));
    const y = Math.sin(brng) * Math.sin(angular) * Math.cos(lat1);
    const x = Math.cos(angular) - Math.sin(lat1) * sinLat2;
    const lon2 = lon1 + Math.atan2(y, x);
    return [lat2 * RAD, ((lon2 * RAD + 540) % 360) - 180];
  }

  async function fetchElevationBatch(points) {
    const lats = points.map((p) => p[0].toFixed(4)).join(",");
    const lons = points.map((p) => p[1].toFixed(4)).join(",");
    const url = `https://api.open-meteo.com/v1/elevation?latitude=${lats}&longitude=${lons}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Open-Meteo Elevation HTTP ${resp.status}`);
    const data = await resp.json();
    if (!Array.isArray(data.elevation) || data.elevation.length !== points.length) {
      throw new Error("Unexpected elevation payload shape");
    }
    return data.elevation;
  }

  async function fetchTerrainHorizon(lat, lon, observerElevM) {
    const azStep = 5; // 72 azimuth samples (every 5 deg)
    const radiiM = [1200, 3500, 9000, 20000, 42000];
    const pts = [[lat, lon]];
    const meta = [];

    for (let az = 0; az < 360; az += azStep) {
      for (let rIdx = 0; rIdx < radiiM.length; rIdx++) {
        pts.push(destinationPoint(lat, lon, az, radiiM[rIdx]));
        meta.push({ az, d: radiiM[rIdx] });
      }
    }

    // Batch in chunks of 95 points (Open-Meteo supports <=100 per GET)
    const elevations = [];
    for (let i = 0; i < pts.length; i += 95) {
      const chunk = pts.slice(i, i + 95);
      const res = await fetchElevationBatch(chunk);
      elevations.push(...res);
    }

    const demCenterElev = elevations[0];
    const obsE = observerElevM != null && Number.isFinite(Number(observerElevM)) ? Number(observerElevM) : demCenterElev;
    // Standard terrestrial refraction factor k ~ 0.13 (reduced at high altitude proportional to P)
    const P = root.LSL_ASTRO ? root.LSL_ASTRO.pressureHpaFromAlt(obsE) : 1013.25;
    const kRefr = 0.13 * (P / 1013.25);
    const R_eff = EARTH_R_M / Math.max(0.5, 1.0 - kRefr);

    const bins = new Array(360 / azStep).fill(-5.0);
    const binDetails = new Array(360 / azStep).fill(null);

    for (let i = 0; i < meta.length; i++) {
      const { az, d } = meta[i];
      const eSample = elevations[i + 1];
      if (eSample == null) continue;
      // Earth curvature drop: -d^2 / (2 * R_eff)
      const curveDrop = (d * d) / (2.0 * R_eff);
      const angleDeg = Math.atan2(eSample - obsE - curveDrop, d) * RAD;
      const bIdx = az / azStep;
      if (angleDeg > bins[bIdx]) {
        bins[bIdx] = Number(angleDeg.toFixed(2));
        binDetails[bIdx] = { az, maxElevM: Math.round(eSample), distKm: Number((d / 1000).toFixed(1)), maskDeg: bins[bIdx] };
      }
    }

    const profile = {
      lat: Number(lat),
      lon: Number(lon),
      demElevationM: Math.round(demCenterElev),
      observerElevationM: Math.round(obsE),
      azStep: azStep,
      anglesDeg: bins,
      details: binDetails,
      fetchedAtIso: new Date().toISOString(),
      source: "Open-Meteo Elevation (Copernicus DEM GLO-90, 90m)"
    };

    const db = loadCache();
    db[cacheId(lat, lon)] = profile;
    saveCache(db);
    return profile;
  }

  function buildInterpolator(profile) {
    if (!profile || !Array.isArray(profile.anglesDeg) || profile.anglesDeg.length === 0) return null;
    const arr = profile.anglesDeg;
    const step = profile.azStep || (360 / arr.length);
    return function (azDeg) {
      const a = ((azDeg % 360) + 360) % 360;
      const pos = a / step;
      const i0 = Math.floor(pos) % arr.length;
      const i1 = (i0 + 1) % arr.length;
      const t = pos - Math.floor(pos);
      return arr[i0] * (1 - t) + arr[i1] * t;
    };
  }

  const API = { fetchTerrainHorizon, getCachedHorizon, buildInterpolator };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  root.LSL_HORIZON = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
