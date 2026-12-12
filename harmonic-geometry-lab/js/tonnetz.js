/* Interactive Tool 1: 3D-Tilted Euler Tonnetz, Real Score Player, Bit-Surprise Meter & Markov Chord Network */
(function () {
  // Build standard 5x4 Euler Tonnetz lattice coordinates:
  // Along col (horizontal): +7 semitones (perfect fifth)
  // Along row (diagonal): +4 semitones (major third), staggered by +0.5 col per row
  const COLS = 6;
  const ROWS = 4;

  function buildLatticeNodes(basePc = 0) {
    const nodes = [];
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        // Horizontal step = +7 (P5); diagonal down-right = +3 (m3), down-left = +4 (M3)
        // Standard Euler layout: row shift +0.5 col; pc = (base + 7*c + 4*r - ... )
        const pc = ((basePc + 7 * c + 4 * r - 7 * Math.floor(r / 2)) % 12 + 12) % 12;
        const gx = c + (r % 2 === 1 ? 0.5 : 0);
        const gy = r * 0.866;
        nodes.push({ r, c, gx, gy, pc });
      }
    }
    return nodes;
  }

  function projectPoint(gx, gy, w, h, tiltDeg) {
    const cx = (COLS - 0.5) / 2;
    const cy = ((ROWS - 1) * 0.866) / 2;
    const dx = gx - cx;
    const dy = gy - cy;
    const rad = (tiltDeg * Math.PI) / 180;
    const scaleX = Math.min(w, h) * 0.19;
    const scaleY = scaleX * Math.cos(rad);
    const persp = 1 / (1 - dy * Math.sin(rad) * 0.14);
    return {
      x: w / 2 + dx * scaleX * persp,
      y: h / 2 + dy * scaleY * persp,
      persp,
    };
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const canvas = document.getElementById("tonnetz-canvas");
    const excerptSel = document.getElementById("tonnetz-excerpt");
    const timbreSel = document.getElementById("tonnetz-timbre");
    const tiltSlider = document.getElementById("tonnetz-tilt");
    const playBtn = document.getElementById("tonnetz-play");
    const stopBtn = document.getElementById("tonnetz-stop");
    const prevBtn = document.getElementById("tonnetz-prev");
    const nextBtn = document.getElementById("tonnetz-next");
    const stepStrip = document.getElementById("tonnetz-steps");
    const readoutEl = document.getElementById("tonnetz-readout");
    const surpriseBar = document.getElementById("tonnetz-surprise-bar");
    const surpriseTxt = document.getElementById("tonnetz-surprise-txt");
    const networkSvgWrap = document.getElementById("tonnetz-network-svg");
    const networkEraSel = document.getElementById("network-era-sel");
    const modeTabs = document.querySelectorAll("[data-tonnetz-mode]");

    if (!canvas) return;

    let excerpts = [];
    let markovData = null;
    let networksData = null;
    let activeExcerpt = null;
    let currentStep = 0;
    let currentMode = "tonnetz";
    let trailCenters = [];
    let latticeNodes = buildLatticeNodes(5); // F-centered so C, G, D, A, E, Am, Dm sit dead-center

    function getStepSurprise(era, prevRn, currRn) {
      if (!markovData?.styles) return null;
      const styleKey = `${era}::major`;
      const styleObj = markovData.styles[styleKey] || markovData.styles["Baroque::major"];
      if (!styleObj) return null;
      const trans = styleObj.bigrams[prevRn];
      let prob = styleObj.unigrams[currRn] || 0.005;
      if (trans) {
        const hit = trans.find((pair) => pair[0] === currRn);
        if (hit) prob = 0.85 * hit[1] + 0.15 * prob;
        else prob = 0.15 * prob;
      }
      prob = Math.max(0.002, Math.min(0.99, prob));
      return { prob, bits: -Math.log2(prob) };
    }

    function renderTonnetzCanvas(highlightPcs = [], rootPc = null, chordLabel = "") {
      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;
      const tilt = parseFloat(tiltSlider?.value || "28");
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = isDark ? "#12161f" : "#faf6ee";
      ctx.fillRect(0, 0, w, h);

      const proj = latticeNodes.map((n) => ({ ...n, ...projectPoint(n.gx, n.gy, w, h, tilt) }));
      const byRC = (r, c) => proj[r * COLS + c];

      // Draw triangles (upward & downward triads)
      const activeSet = new Set(highlightPcs);
      const triCenters = [];

      for (let r = 0; r < ROWS - 1; r++) {
        for (let c = 0; c < COLS - 1; c++) {
          const a = byRC(r, c);
          const b = byRC(r, c + 1);
          const d = byRC(r + 1, c);
          const e = byRC(r + 1, c + 1);
          const tris = r % 2 === 0 ? [[a, b, d], [b, d, e]] : [[a, b, e], [a, d, e]];
          tris.forEach((tri) => {
            const pcs = tri.map((t) => t.pc);
            const hits = pcs.filter((p) => activeSet.has(p)).length;
            const fullHit = hits === 3;
            ctx.beginPath();
            ctx.moveTo(tri[0].x, tri[0].y);
            ctx.lineTo(tri[1].x, tri[1].y);
            ctx.lineTo(tri[2].x, tri[2].y);
            ctx.closePath();
            if (fullHit) {
              ctx.fillStyle = isDark ? "rgba(228, 113, 74, 0.34)" : "rgba(184, 74, 39, 0.25)";
              ctx.fill();
              ctx.strokeStyle = isDark ? "#e4714a" : "#b84a27";
              ctx.lineWidth = 2.2;
              ctx.stroke();
              triCenters.push({
                x: (tri[0].x + tri[1].x + tri[2].x) / 3,
                y: (tri[0].y + tri[1].y + tri[2].y) / 3,
              });
            } else {
              ctx.strokeStyle = isDark ? "rgba(241,236,226,0.11)" : "rgba(24,28,36,0.12)";
              ctx.lineWidth = 1;
              ctx.stroke();
            }
          });
        }
      }

      // Draw harmonic trajectory trail across recent steps
      if (trailCenters.length > 1) {
        ctx.save();
        ctx.strokeStyle = isDark ? "#56b4cf" : "#1e5f74";
        ctx.lineWidth = 2.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        trailCenters.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
        ctx.stroke();
        ctx.restore();
      }

      // Draw pitch-class vertices
      proj.forEach((p) => {
        const isAct = activeSet.has(p.pc);
        const isRoot = p.pc === rootPc;
        const rad = (isRoot ? 19 : isAct ? 16 : 13) * Math.min(1.15, Math.max(0.85, p.persp));
        ctx.beginPath();
        ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
        ctx.fillStyle = isRoot
          ? (isDark ? "#e4714a" : "#b84a27")
          : isAct
            ? (isDark ? "#283649" : "#ffffff")
            : (isDark ? "#1a202c" : "#efe9dd");
        ctx.fill();
        ctx.lineWidth = isAct ? 2.4 : 1;
        ctx.strokeStyle = isAct ? (isDark ? "#e4714a" : "#b84a27") : (isDark ? "#354054" : "#c6bdb0");
        ctx.stroke();

        ctx.fillStyle = isRoot ? "#ffffff" : isAct ? (isDark ? "#f1ece2" : "#181c24") : (isDark ? "#8d96a6" : "#626a7a");
        ctx.font = `${isAct ? "700" : "500"} 12px "JetBrains Mono", monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(window.CantusTheory.pcToName(p.pc), p.x, p.y);
      });

      if (chordLabel) {
        ctx.fillStyle = isDark ? "rgba(18,22,31,0.82)" : "rgba(255,253,249,0.86)";
        ctx.fillRect(14, 14, 180, 34);
        ctx.strokeStyle = isDark ? "#333d4f" : "#d8d0c2";
        ctx.strokeRect(14, 14, 180, 34);
        ctx.fillStyle = isDark ? "#f1ece2" : "#181c24";
        ctx.font = "700 13px Georgia, serif";
        ctx.textAlign = "left";
        ctx.fillText(chordLabel, 24, 31);
      }
      return triCenters[0] || null;
    }

    function showStep(idx, playSound = false) {
      if (!activeExcerpt) return;
      currentStep = Math.max(0, Math.min(activeExcerpt.steps.length - 1, idx));
      const st = activeExcerpt.steps[currentStep];
      const pcs = [...new Set(st.midis.map((m) => m % 12))];
      const rootPc = st.midis[0] % 12;

      const center = renderTonnetzCanvas(pcs, rootPc, `${st.rn} (${pcs.map(window.CantusTheory.pcToName).join("-")})`);
      if (center) {
        trailCenters.push(center);
        if (trailCenters.length > 8) trailCenters.shift();
      }

      [...stepStrip.querySelectorAll(".chord-chip")].forEach((c, i) => c.classList.toggle("playing", i === currentStep));

      if (readoutEl) {
        readoutEl.textContent = `Step ${currentStep + 1}/${activeExcerpt.steps.length} · ${st.rn} · Notes: ${st.midis.map(window.CantusTheory.midiToName).join(" ")}`;
      }

      if (currentStep > 0 && surpriseTxt && surpriseBar) {
        const prevRn = activeExcerpt.steps[currentStep - 1].rn;
        const surp = getStepSurprise(activeExcerpt.era, prevRn, st.rn);
        if (surp) {
          surpriseTxt.textContent = `${prevRn} → ${st.rn}: ${surp.bits.toFixed(2)} bits (P ≈ ${(surp.prob * 100).toFixed(1)}% in ${activeExcerpt.era})`;
          surpriseBar.style.width = `${Math.min(100, (surp.bits / 8.5) * 100).toFixed(1)}%`;
        }
      } else if (surpriseTxt && surpriseBar) {
        surpriseTxt.textContent = `Initial tonic/opening chord (${st.rn})`;
        surpriseBar.style.width = "12%";
      }

      if (playSound) {
        window.CantusAudio.playChord(st.midis, 0.85, timbreSel.value);
      }
    }

    function loadExcerpt(id) {
      window.CantusAudio.stopAll();
      activeExcerpt = excerpts.find((e) => e.id === id) || excerpts[0];
      if (!activeExcerpt) return;
      trailCenters = [];
      stepStrip.innerHTML = "";
      activeExcerpt.steps.forEach((st, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chord-chip";
        chip.innerHTML = `<span class="rn">${st.rn}</span><span class="notes">${st.midis.map(window.CantusTheory.midiToName).slice(0, 3).join(" ")}</span>`;
        chip.addEventListener("click", () => showStep(idx, true));
        stepStrip.appendChild(chip);
      });
      showStep(0, false);
    }

    function renderNetworkGraph(era) {
      if (!networkSvgWrap || !window.d3 || !networksData?.era_graphs?.[era]) return;
      networkSvgWrap.innerHTML = "";
      const graph = networksData.era_graphs[era];
      const w = 680;
      const h = 420;
      const cx = w / 2;
      const cy = h / 2;
      const radius = 152;
      const svg = d3.select(networkSvgWrap).append("svg").attr("viewBox", `0 0 ${w} ${h}`);

      const defs = svg.append("defs");
      defs
        .append("marker")
        .attr("id", "arrow-head")
        .attr("viewBox", "0 -5 10 10")
        .attr("refX", 22)
        .attr("refY", 0)
        .attr("markerWidth", 6)
        .attr("markerHeight", 6)
        .attr("orient", "auto")
        .append("path")
        .attr("d", "M0,-5L10,0L0,5")
        .attr("fill", "var(--color-ink-muted)");

      const nodes = graph.nodes.map((n, i) => {
        const ang = (i / graph.nodes.length) * Math.PI * 2 - Math.PI / 2;
        return { ...n, x: cx + Math.cos(ang) * radius, y: cy + Math.sin(ang) * radius };
      });
      const nodeMap = Object.fromEntries(nodes.map((n) => [n.id, n]));
      const eraCol = window.CantusLab.ERA_COLORS[era] || "#1e5f74";

      const links = svg
        .append("g")
        .selectAll("path")
        .data(graph.edges)
        .join("path")
        .attr("fill", "none")
        .attr("stroke", eraCol)
        .attr("stroke-opacity", (d) => Math.min(0.88, 0.18 + d.prob * 1.1))
        .attr("stroke-width", (d) => Math.max(1, d.prob * 10))
        .attr("marker-end", "url(#arrow-head)")
        .attr("d", (d) => {
          const s = nodeMap[d.source];
          const t = nodeMap[d.target];
          if (!s || !t) return "";
          const mx = (s.x + t.x) / 2 + (cy - (s.y + t.y) / 2) * 0.18;
          const my = (s.y + t.y) / 2 + ((s.x + t.x) / 2 - cx) * 0.18;
          return `M${s.x},${s.y} Q${mx},${my} ${t.x},${t.y}`;
        });

      const nodeG = svg
        .append("g")
        .selectAll("g")
        .data(nodes)
        .join("g")
        .style("cursor", "pointer")
        .on("click", (_, d) => {
          const parsed = window.CantusTheory.parseSingleRN(d.id, 0, "major");
          if (parsed) {
            const voiced = parsed.pcs.map((p, idx) => 60 + p + (idx === 0 ? -12 : 0));
            window.CantusAudio.playChord(voiced, 0.9, timbreSel.value);
          }
          links.attr("stroke-opacity", (e) => (e.source === d.id ? 0.95 : 0.08));
        });

      nodeG
        .append("circle")
        .attr("cx", (d) => d.x)
        .attr("cy", (d) => d.y)
        .attr("r", (d) => Math.max(15, Math.min(28, 12 + d.share * 65)))
        .attr("fill", "var(--color-surface-elevated)")
        .attr("stroke", eraCol)
        .attr("stroke-width", 2.2);

      nodeG
        .append("text")
        .attr("x", (d) => d.x)
        .attr("y", (d) => d.y + 4)
        .attr("text-anchor", "middle")
        .attr("fill", "var(--color-ink)")
        .style("font-size", "11px")
        .style("font-weight", "700")
        .style("font-family", "var(--font-serif)")
        .text((d) => d.id);
    }

    // Click directly on Tonnetz canvas to trigger nearest pitch class + triad!
    canvas.addEventListener("click", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
      const y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
      const tilt = parseFloat(tiltSlider?.value || "28");
      let best = null, bestDist = Infinity;
      latticeNodes.forEach((n) => {
        const pt = projectPoint(n.gx, n.gy, canvas.width, canvas.height, tilt);
        const d = Math.hypot(pt.x - x, pt.y - y);
        if (d < bestDist) { bestDist = d; best = n; }
      });
      if (best && bestDist < 34) {
        const triad = [best.pc, (best.pc + 4) % 12, (best.pc + 7) % 12];
        const midis = [48 + triad[0], 60 + triad[0], 60 + triad[1], 60 + triad[2]];
        renderTonnetzCanvas(triad, best.pc, `${window.CantusTheory.pcToName(best.pc)} Major`);
        window.CantusAudio.playChord(midis, 0.9, timbreSel.value);
      }
    });

    modeTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        currentMode = tab.getAttribute("data-tonnetz-mode");
        modeTabs.forEach((t) => t.classList.toggle("active", t === tab));
        document.getElementById("tonnetz-view-panel").style.display = currentMode === "tonnetz" ? "block" : "none";
        document.getElementById("network-view-panel").style.display = currentMode === "network" ? "block" : "none";
        if (currentMode === "network") renderNetworkGraph(networkEraSel.value);
      });
    });

    tiltSlider?.addEventListener("input", () => showStep(currentStep, false));
    excerptSel?.addEventListener("change", () => loadExcerpt(excerptSel.value));
    prevBtn?.addEventListener("click", () => showStep(currentStep - 1, true));
    nextBtn?.addEventListener("click", () => showStep(currentStep + 1, true));
    stopBtn?.addEventListener("click", () => window.CantusAudio.stopAll());
    playBtn?.addEventListener("click", () => {
      if (!activeExcerpt) return;
      trailCenters = [];
      window.CantusAudio.playSequence(
        activeExcerpt.steps,
        activeExcerpt.tempo_bpm || 88,
        timbreSel.value,
        (idx) => showStep(idx, false),
        () => {}
      );
    });
    networkEraSel?.addEventListener("change", () => renderNetworkGraph(networkEraSel.value));
    window.addEventListener("themechange", () => {
      showStep(currentStep, false);
      if (currentMode === "network") renderNetworkGraph(networkEraSel.value);
    });

    try {
      [excerpts, markovData, networksData] = await Promise.all([
        window.CantusLab.loadJSON("data/web_excerpts.json"),
        window.CantusLab.loadJSON("data/web_markov.json"),
        window.CantusLab.loadJSON("data/web_networks.json"),
      ]);
      if (excerptSel) {
        excerptSel.innerHTML = excerpts.map((e) => `<option value="${e.id}">${e.title}</option>`).join("");
        loadExcerpt(excerpts[2]?.id || excerpts[0]?.id);
      }
    } catch (err) {
      console.error("Failed loading Tonnetz datasets:", err);
    }
  });
})();
