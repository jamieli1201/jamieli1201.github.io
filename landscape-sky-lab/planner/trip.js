/* Trip Board persistence, GPX waypoint/route import-export, and RFC 5545 ICS calendar export. */
(function (root) {
  "use strict";

  const TRIP_KEY = "lsl_trip_board_v1";

  const EXAMPLE_SPOTS = [
    { id: "tibet-namtso", name: "Namtso North Shore (Example)", lat: 30.861, lon: 90.875, elevationM: 4725, tzOffset: 8, notes: "Nyenchen Tanglha reflection + high-altitude Milky Way" },
    { id: "tibet-yamdrok", name: "Kamba La / Yamdrok Overlook (Example)", lat: 29.193, lon: 90.617, elevationM: 4794, tzOffset: 8, notes: "Turquoise lake serpentine bend, sunrise alpenglow" },
    { id: "tibet-rongbuk", name: "Rongbuk / Everest North View (Example)", lat: 28.198, lon: 86.827, elevationM: 5030, tzOffset: 8, notes: "North Face golden hour & Polaris framing" },
    { id: "tibet-kailash", name: "Lake Manasarovar / Kailash (Example)", lat: 30.728, lon: 81.362, elevationM: 4590, tzOffset: 8, notes: "South-facing sacred peak + summer Milky Way core" },
    { id: "lhasa-potala", name: "Lhasa Yaowang Hill Overlook (Example)", lat: 29.655, lon: 91.112, elevationM: 3655, tzOffset: 8, notes: "Blue hour cityscape & acclimatization day 1" }
  ];

  function loadSpots() {
    try {
      const saved = JSON.parse(localStorage.getItem(TRIP_KEY) || "null");
      if (Array.isArray(saved) && saved.length > 0) return saved;
    } catch (e) {}
    return JSON.parse(JSON.stringify(EXAMPLE_SPOTS));
  }

  function saveSpots(spots) {
    try { localStorage.setItem(TRIP_KEY, JSON.stringify(spots)); } catch (e) {}
  }

  function escapeXml(s) {
    return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function exportGpx(spots) {
    const wpts = spots.map((s) =>
      `  <wpt lat="${Number(s.lat).toFixed(6)}" lon="${Number(s.lon).toFixed(6)}">\n` +
      `    <ele>${Math.round(s.elevationM || 0)}</ele>\n` +
      `    <name>${escapeXml(s.name)}</name>\n` +
      `    <desc>${escapeXml(s.notes || "")}</desc>\n` +
      `  </wpt>`
    ).join("\n");
    return `<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="Landscape & Night-Sky Lab" xmlns="http://www.topografix.com/GPX/1/1">\n${wpts}\n</gpx>\n`;
  }

  function parseGpx(xmlText) {
    const doc = new DOMParser().parseFromString(xmlText, "application/xml");
    if (doc.querySelector("parsererror")) throw new Error("Invalid GPX XML file");
    const out = [];
    const wpts = [...doc.querySelectorAll("wpt, trkpt, rtept")];
    wpts.forEach((el, idx) => {
      const lat = parseFloat(el.getAttribute("lat"));
      const lon = parseFloat(el.getAttribute("lon"));
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
      const eleEl = el.querySelector("ele");
      const nameEl = el.querySelector("name");
      const descEl = el.querySelector("desc");
      const estTz = Math.round(lon / 15);
      out.push({
        id: "gpx-" + Date.now() + "-" + idx,
        name: nameEl ? nameEl.textContent.trim() : `Waypoint ${idx + 1}`,
        lat: Number(lat.toFixed(5)),
        lon: Number(lon.toFixed(5)),
        elevationM: eleEl && Number.isFinite(parseFloat(eleEl.textContent)) ? Math.round(parseFloat(eleEl.textContent)) : 0,
        tzOffset: estTz,
        notes: descEl ? descEl.textContent.trim() : "Imported from GPX"
      });
    });
    return out;
  }

  function fmtIcsDate(isoStr) {
    return new Date(isoStr).toISOString().replace(/[-:]/g, "").replace(/\.\d{3}Z$/, "Z");
  }

  function exportIcs(spot, daySummary) {
    const events = [];
    const addEvt = (uid, summary, startIso, endIso, desc) => {
      if (!startIso || !endIso) return;
      events.push([
        "BEGIN:VEVENT",
        `UID:${uid}@landscape-sky-lab`,
        `DTSTAMP:${fmtIcsDate(new Date().toISOString())}`,
        `DTSTART:${fmtIcsDate(startIso)}`,
        `DTEND:${fmtIcsDate(endIso)}`,
        `SUMMARY:${summary}`,
        `LOCATION:${spot.name} (${spot.lat.toFixed(4)}, ${spot.lon.toFixed(4)})`,
        `DESCRIPTION:${desc.replace(/\n/g, "\\n")}`,
        "END:VEVENT"
      ].join("\r\n"));
    };

    const rises = daySummary.terrainSunEvents.filter((e) => e.direction === "rise");
    const sets = daySummary.terrainSunEvents.filter((e) => e.direction === "set");
    if (rises[0]) {
      const t = new Date(rises[0].timeMs);
      addEvt(`sr-${spot.id}-${daySummary.date}`, `Sunrise — ${spot.name}`, new Date(t.getTime() - 35 * 60000).toISOString(), new Date(t.getTime() + 35 * 60000).toISOString(), `Terrain sunrise @ Az ${rises[0].state.sun.azimuthDeg.toFixed(1)} deg`);
    }
    if (sets[0]) {
      const t = new Date(sets[0].timeMs);
      addEvt(`ss-${spot.id}-${daySummary.date}`, `Sunset — ${spot.name}`, new Date(t.getTime() - 40 * 60000).toISOString(), new Date(t.getTime() + 30 * 60000).toISOString(), `Terrain sunset @ Az ${sets[0].state.sun.azimuthDeg.toFixed(1)} deg`);
    }
    if (daySummary.milkyWay.windowStartIso && daySummary.milkyWay.windowEndIso) {
      addEvt(`mw-${spot.id}-${daySummary.date}`, `Milky Way Core — ${spot.name}`, daySummary.milkyWay.windowStartIso, daySummary.milkyWay.windowEndIso, `Visible ${daySummary.milkyWay.visibleMinutes} min; Peak core alt ${daySummary.milkyWay.peakCoreAltDeg ? daySummary.milkyWay.peakCoreAltDeg.toFixed(1) : "?"} deg`);
    }

    return [
      "BEGIN:VCALENDAR",
      "VERSION:2.0",
      "PRODID:-//Jamie Li//Landscape & Night-Sky Lab//EN",
      ...events,
      "END:VCALENDAR",
      ""
    ].join("\r\n");
  }

  const API = { EXAMPLE_SPOTS, loadSpots, saveSpots, exportGpx, parseGpx, exportIcs };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  root.LSL_TRIP = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
