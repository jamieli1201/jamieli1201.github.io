/* Interactive Tool 3: Browser MusicXML / .mxl / .mid / Piano-Keyboard / Text Analyzer & ML Classifier */
(function () {
  const SAMPLE_INPUTS = {
    bach_clean: {
      label: "Bach-style Chorale (Clean 4-Voice SATB)",
      key: "C major",
      tonic: 0,
      mode: "major",
      slices: [
        { offset: 0, measure: 1, dur: 1, midis: [48, 55, 64, 72] },
        { offset: 1, measure: 1, dur: 1, midis: [45, 57, 64, 72] },
        { offset: 2, measure: 1, dur: 1, midis: [50, 57, 65, 69] },
        { offset: 3, measure: 1, dur: 1, midis: [43, 55, 62, 71] },
        { offset: 4, measure: 2, dur: 1, midis: [48, 55, 64, 72] },
        { offset: 5, measure: 2, dur: 1, midis: [41, 57, 65, 72] },
        { offset: 6, measure: 2, dur: 1, midis: [43, 53, 62, 71] },
        { offset: 7, measure: 2, dur: 1, midis: [48, 52, 64, 72] },
      ],
    },
    homework_flawed: {
      label: "Theory Homework Draft (Intentional ∥5ths & Crossing)",
      key: "C major",
      tonic: 0,
      mode: "major",
      slices: [
        { offset: 0, measure: 1, dur: 1, midis: [48, 55, 64, 72] },
        { offset: 1, measure: 1, dur: 1, midis: [50, 57, 65, 74] }, // Parallel 5ths & 8ves in all voices!
        { offset: 2, measure: 1, dur: 1, midis: [52, 59, 67, 76] }, // More parallel 5ths & 8ves!
        { offset: 3, measure: 2, dur: 1, midis: [53, 60, 72, 69] }, // Voice crossing A > S!
        { offset: 4, measure: 2, dur: 1, midis: [43, 55, 62, 71] },
        { offset: 5, measure: 2, dur: 1, midis: [48, 52, 64, 72] },
      ],
    },
    romantic_chrom: {
      label: "Romantic Chromatic Phrase (bVI, N6, Ger+6)",
      key: "A minor",
      tonic: 9,
      mode: "minor",
      text: "a: i VI iv6 N6 Ger+6 Cad64 V7 i",
    },
  };

  function cosineSimilarity(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    return na > 0 && nb > 0 ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
  }

  function buildPiano(container, selectedSet, onToggle) {
    container.innerHTML = "";
    const whites = [0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 21, 23];
    const blacks = [
      { off: 1, leftPct: 4.5 }, { off: 3, leftPct: 11.6 },
      { off: 6, leftPct: 26.0 }, { off: 8, leftPct: 33.1 }, { off: 10, leftPct: 40.3 },
      { off: 13, leftPct: 54.5 }, { off: 15, leftPct: 61.7 },
      { off: 18, leftPct: 76.0 }, { off: 20, leftPct: 83.2 }, { off: 22, leftPct: 90.3 },
    ];
    whites.forEach((off) => {
      const m = 60 + off;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "piano-white" + (selectedSet.has(m) ? " active" : "");
      btn.textContent = window.CantusTheory.midiToName(m);
      btn.addEventListener("click", () => onToggle(m));
      container.appendChild(btn);
    });
    blacks.forEach(({ off, leftPct }) => {
      const m = 60 + off;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "piano-black" + (selectedSet.has(m) ? " active" : "");
      btn.style.left = `${leftPct}%`;
      btn.textContent = window.CantusTheory.pcToName(m % 12);
      btn.addEventListener("click", (e) => { e.stopPropagation(); onToggle(m); });
      container.appendChild(btn);
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const dropzone = document.getElementById("an-dropzone");
    const fileInput = document.getElementById("an-file-input");
    const textArea = document.getElementById("an-text-input");
    const parseTextBtn = document.getElementById("an-parse-text");
    const presetBtns = document.querySelectorAll("[data-an-sample]");
    const pianoWrap = document.getElementById("an-piano");
    const addPianoBtn = document.getElementById("an-add-piano-chord");
    const clearPianoBtn = document.getElementById("an-clear-piano");
    const playScoreBtn = document.getElementById("an-play-score");
    const stopScoreBtn = document.getElementById("an-stop-score");

    const sourceBadge = document.getElementById("an-source-label");
    const metricsGrid = document.getElementById("an-metrics-grid");
    const eraBarsEl = document.getElementById("an-era-bars");
    const compBarsEl = document.getElementById("an-comp-bars");
    const neighborsEl = document.getElementById("an-neighbors");
    const violationsBody = document.getElementById("an-violations-tbody");
    const chordSeqEl = document.getElementById("an-chord-seq");
    const pcChartEl = document.getElementById("an-pc-chart");

    if (!dropzone) return;

    let classifierData = null;
    let neighborsData = null;
    let resultsData = null;
    let activeSlices = [];
    const pianoSelected = new Set([60, 64, 67]);

    function renderProbabilityBars(container, list) {
      if (!container) return;
      container.innerHTML = list
        .slice(0, 5)
        .map((item, idx) => {
          const pct = (item.prob * 100).toFixed(1);
          const col = window.CantusLab.ERA_COLORS[item.label] || (idx === 0 ? "var(--color-accent)" : "var(--color-teal)");
          return `<div style="margin-bottom:0.48rem;">
            <div style="display:flex; justify-content:space-between; font-size:0.84rem;">
              <strong>${item.label}</strong>
              <span class="mono">${pct}%</span>
            </div>
            <div style="height:8px; background:var(--color-surface-alt); border-radius:4px; overflow:hidden; margin-top:2px;">
              <div style="width:${pct}%; height:100%; background:${col};"></div>
            </div>
          </div>`;
        })
        .join("");
    }

    function renderScaleDegreeProfile(relPc) {
      if (!pcChartEl || !window.d3) return;
      pcChartEl.innerHTML = "";
      const labels = ["1 (T)", "b2", "2", "b3", "3", "4", "#4/b5", "5 (D)", "b6", "6", "b7", "7 (LT)"];
      const w = 520, h = 190, m = { top: 14, right: 12, bottom: 28, left: 36 };
      const svg = d3.select(pcChartEl).append("svg").attr("viewBox", `0 0 ${w} ${h}`);
      const x = d3.scaleBand().domain(labels).range([m.left, w - m.right]).padding(0.22);
      const yMax = Math.max(0.32, ...relPc);
      const y = d3.scaleLinear().domain([0, yMax]).range([h - m.bottom, m.top]);
      const axisCol = getComputedStyle(document.documentElement).getPropertyValue("--color-ink-muted").trim() || "#525a69";

      svg.append("g").attr("transform", `translate(0,${h - m.bottom})`).call(d3.axisBottom(x)).attr("color", axisCol).style("font-size", "10px");
      svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).ticks(4, ".0%")).attr("color", axisCol).style("font-size", "10px");

      svg
        .selectAll("rect")
        .data(relPc)
        .join("rect")
        .attr("x", (_, i) => x(labels[i]))
        .attr("y", (d) => y(d))
        .attr("width", x.bandwidth())
        .attr("height", (d) => h - m.bottom - y(d))
        .attr("rx", 3)
        .attr("fill", (_, i) => ([0, 2, 4, 5, 7, 9, 11].includes(i) ? "var(--color-teal)" : "var(--color-accent)"));
    }

    function analyzeSlices(slices, labelText, explicitTonic = null, explicitMode = null) {
      activeSlices = slices;
      if (sourceBadge) sourceBadge.textContent = labelText;

      // Estimate key from raw pitch weights first
      const rawPc = new Array(12).fill(0);
      slices.forEach((s) => (s.midis || []).forEach((m) => { rawPc[m % 12] += s.dur || 1; }));
      const ks = window.CantusTheory.estimateKeyKS(rawPc);
      const tonicPc = explicitTonic !== null ? explicitTonic : ks.tonicPc;
      const mode = explicitMode || ks.mode;

      const audit = window.CantusTheory.auditVoiceLeading(slices, tonicPc, mode);

      // Update KPI summary
      if (metricsGrid) {
        metricsGrid.innerHTML = `
          <div class="kpi-card"><div class="kpi-value">${audit.nSlices}</div><div class="kpi-label">Chord Slices</div><div class="kpi-sub">Key est: ${ks.label} (r=${ks.r.toFixed(2)})</div></div>
          <div class="kpi-card"><div class="kpi-value">${(audit.contraryRate * 100).toFixed(1)}%</div><div class="kpi-label">Contrary Motion</div><div class="kpi-sub">VL L1: ${audit.meanVL.toFixed(2)} semi</div></div>
          <div class="kpi-card"><div class="kpi-value">${audit.p5Count} / ${audit.p8Count}</div><div class="kpi-label">∥5ths / ∥8ves Flags</div><div class="kpi-sub">${audit.parallelFifthsPer100.toFixed(1)} ∥5ths per 100 pairs</div></div>
          <div class="kpi-card"><div class="kpi-value">${(audit.features.chromatic_rate * 100).toFixed(1)}%</div><div class="kpi-label">Chromatic &amp; Applied</div><div class="kpi-sub">7ths: ${(audit.features.seventh_rate * 100).toFixed(1)}% · H=${audit.features.chord_entropy_bits.toFixed(2)}b</div></div>
        `;
      }

      // Chord sequence strip
      if (chordSeqEl) {
        chordSeqEl.innerHTML = "";
        slices.slice(0, 32).forEach((s, idx) => {
          const rn = audit.romanLabels[idx]?.raw || "Chord";
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "chord-chip";
          chip.innerHTML = `<span class="rn">${rn}</span><span class="notes">${s.midis.map(window.CantusTheory.midiToName).slice(0, 3).join(" ")}</span>`;
          chip.addEventListener("click", () => window.CantusAudio.playChord(s.midis, 0.85, "piano"));
          chordSeqEl.appendChild(chip);
        });
      }

      // Violations table
      if (violationsBody) {
        if (!audit.violations.length) {
          violationsBody.innerHTML = `<tr><td colspan="3" style="color:var(--color-sage); font-weight:600;">No strict parallel fifths, parallel octaves, voice crossings, or large upper-voice leaps detected.</td></tr>`;
        } else {
          violationsBody.innerHTML = audit.violations
            .slice(0, 40)
            .map((v) => `<tr><td class="mono">m.${v.measure}</td><td><span class="badge ${v.type.includes("Parallel") || v.type.includes("Crossing") ? "badge-danger" : "badge-ochre"}">${v.type}</span></td><td class="small">${v.detail}</td></tr>`)
            .join("");
        }
      }

      renderScaleDegreeProfile(audit.relPcProfile);

      // Run Python-exported ML Classifiers in JS
      if (classifierData) {
        const eraProbs = window.CantusTheory.predictLinearClassifier(audit.features, classifierData.era_model);
        const compProbs = window.CantusTheory.predictLinearClassifier(audit.features, classifierData.composer_model);
        renderProbabilityBars(eraBarsEl, eraProbs);
        renderProbabilityBars(compBarsEl, compProbs);
      }

      // Cosine nearest corpus works
      if (neighborsData && neighborsEl) {
        const vec = neighborsData.features.map((f) => audit.features[f] || 0);
        const ranked = neighborsData.works
          .map((w) => ({ ...w, sim: cosineSimilarity(vec, w.vec) }))
          .sort((a, b) => b.sim - a.sim)
          .slice(0, 3);
        neighborsEl.innerHTML = ranked
          .map((w) => `<li style="margin-bottom:0.4rem;"><strong>${w.label}</strong> <span class="badge">${w.era}</span> <span class="mono small muted">(cos = ${w.sim.toFixed(3)})</span></li>`)
          .join("");
      }
    }

    function parseAndAnalyzeText(rawStr) {
      let str = (rawStr || "").trim();
      if (!str) return;
      let tonic = 0, mode = "major";
      const keyMatch = str.match(/^([A-Ga-g][#b]?):\s*(.+)$/);
      if (keyMatch) {
        const kRoot = keyMatch[1];
        tonic = window.CantusTheory.noteStrToPc(kRoot) ?? 0;
        mode = kRoot[0] === kRoot[0].toLowerCase() ? "minor" : "major";
        str = keyMatch[2];
      }
      const tokens = str.split(/[\s,|]+/).filter(Boolean).slice(0, 64);
      const parsed = tokens.map((tok) => window.CantusTheory.parseChordTextSymbol(tok, tonic, mode)).filter(Boolean);
      if (!parsed.length) return;
      const satb = window.CantusTheory.voiceLeadSATB(parsed, tonic, mode, true);
      const slices = satb.map((s, idx) => ({
        offset: idx,
        measure: Math.floor(idx / 4) + 1,
        dur: 1,
        midis: s.midis,
        rnObj: parsed[idx],
      }));
      analyzeSlices(slices, `Text Input (${tokens.length} chords · ${window.CantusTheory.pcToName(tonic)} ${mode})`, tonic, mode);
    }

    async function handleFile(file) {
      if (!file) return;
      const name = file.name.toLowerCase();
      try {
        let slices;
        if (name.endsWith(".mxl")) {
          const buf = await file.arrayBuffer();
          slices = await window.CantusIO.parseMXLBuffer(buf);
        } else if (name.endsWith(".xml") || name.endsWith(".musicxml")) {
          const txt = await file.text();
          slices = window.CantusIO.parseMusicXMLString(txt);
        } else if (name.endsWith(".mid") || name.endsWith(".midi")) {
          const buf = await file.arrayBuffer();
          slices = window.CantusIO.parseMIDIBuffer(buf);
        } else {
          alert("Please upload a .mxl, .musicxml, .xml, .mid, or .midi file.");
          return;
        }
        analyzeSlices(slices, `Uploaded File: ${file.name} (${slices.length} slices)`);
      } catch (err) {
        alert(`Could not parse ${file.name}: ${err.message}`);
      }
    }

    // Dropzone wiring
    dropzone.addEventListener("click", () => fileInput?.click());
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      handleFile(e.dataTransfer?.files?.[0]);
    });
    fileInput?.addEventListener("change", () => handleFile(fileInput.files?.[0]));

    parseTextBtn?.addEventListener("click", () => parseAndAnalyzeText(textArea.value));

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-an-sample");
        const s = SAMPLE_INPUTS[key];
        if (!s) return;
        if (s.text) {
          textArea.value = s.text;
          parseAndAnalyzeText(s.text);
        } else {
          analyzeSlices(s.slices, s.label, s.tonic, s.mode);
        }
      });
    });

    // Interactive Piano Chord Builder
    function refreshPiano() {
      buildPiano(pianoWrap, pianoSelected, (midi) => {
        if (pianoSelected.has(midi)) pianoSelected.delete(midi);
        else pianoSelected.add(midi);
        refreshPiano();
        if (pianoSelected.size) window.CantusAudio.playChord([...pianoSelected], 0.5, "piano");
      });
    }
    refreshPiano();

    addPianoBtn?.addEventListener("click", () => {
      if (!pianoSelected.size) return;
      const midis = [...pianoSelected].sort((a, b) => a - b);
      const nextOffset = activeSlices.length ? activeSlices[activeSlices.length - 1].offset + 1 : 0;
      const updated = [...activeSlices, { offset: nextOffset, measure: Math.floor(nextOffset / 4) + 1, dur: 1, midis }];
      analyzeSlices(updated, `Custom Piano Progression (${updated.length} chords)`);
    });

    clearPianoBtn?.addEventListener("click", () => {
      activeSlices = [];
      analyzeSlices([{ offset: 0, measure: 1, dur: 1, midis: [48, 55, 64, 72] }], "Cleared — Starter C Major Triad");
    });

    playScoreBtn?.addEventListener("click", () => {
      if (!activeSlices.length) return;
      const seq = activeSlices.slice(0, 48).map((s, idx) => ({ ...s, offset: idx * 0.85, dur: 0.8 }));
      window.CantusAudio.playSequence(seq, 88, "piano");
    });
    stopScoreBtn?.addEventListener("click", () => window.CantusAudio.stopAll());

    try {
      [classifierData, neighborsData, resultsData] = await Promise.all([
        window.CantusLab.loadJSON("data/web_classifier.json"),
        window.CantusLab.loadJSON("data/web_corpus_neighbors.json"),
        window.CantusLab.loadJSON("data/results.json"),
      ]);
      analyzeSlices(SAMPLE_INPUTS.homework_flawed.slices, SAMPLE_INPUTS.homework_flawed.label, 0, "major");
    } catch (e) {
      console.error("Failed loading classifier models:", e);
    }
  });
})();
