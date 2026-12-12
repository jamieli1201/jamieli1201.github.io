/* Interactive Tool 4: 4-Voice Counterpoint Physics Sandbox & Historical Comparator */
(function () {
  const PRESETS = {
    clean: {
      label: "Clean SATB Cadence (Zero Violations)",
      chords: [
        [48, 55, 64, 72], // I
        [45, 57, 64, 72], // vi
        [41, 57, 65, 69], // IV6 / ii6
        [43, 55, 62, 71], // V
        [48, 52, 64, 72], // I
      ],
    },
    p5_trap: {
      label: "Parallel Fifths & Octaves Trap",
      chords: [
        [48, 55, 64, 72],
        [50, 57, 65, 74],
        [52, 59, 67, 76],
        [55, 62, 71, 79],
        [48, 55, 64, 72],
      ],
    },
    bach_diss: {
      label: "Bach-Style Contrary Motion & V7 Suspension",
      chords: [
        [48, 55, 64, 72],
        [50, 57, 65, 71], // V4/3 or vii°/V feel
        [52, 55, 64, 72],
        [43, 53, 62, 71], // V7
        [48, 52, 64, 72],
      ],
    },
  };

  function midiToStaffY(midi, isTreble) {
    // Map diatonic-ish step height neatly onto grand staff
    const stepMap = [0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6];
    const isSharp = [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0][((midi % 12) + 12) % 12];
    const oct = Math.floor(midi / 12) - 1;
    const diatonicIdx = oct * 7 + stepMap[((midi % 12) + 12) % 12];
    // Reference: C4 (midi 60) -> diatonicIdx = 28
    // Treble bottom line E4 = 30; Bass bottom line G2 = 18
    const refStep = isTreble ? 30 : 18;
    const baseY = isTreble ? 118 : 228;
    return { y: baseY - (diatonicIdx - refStep) * 6, sharp: isSharp };
  }

  function drawGrandStaff(canvas, chords, violations, activeIdx = -1) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = isDark ? "#12161f" : "#faf6ee";
    ctx.fillRect(0, 0, w, h);

    const staffCol = isDark ? "rgba(241,236,226,0.28)" : "rgba(24,28,36,0.28)";
    ctx.strokeStyle = staffCol;
    ctx.lineWidth = 1.1;

    // Treble 5 lines (y = 118, 106, 94, 82, 70) & Bass 5 lines (y = 228, 216, 204, 192, 180)
    [70, 82, 94, 106, 118, 180, 192, 204, 216, 228].forEach((y) => {
      ctx.beginPath();
      ctx.moveTo(46, y);
      ctx.lineTo(w - 22, y);
      ctx.stroke();
    });

    // Clef labels
    ctx.fillStyle = isDark ? "#a6afbe" : "#4d5563";
    ctx.font = "700 22px Georgia, serif";
    ctx.fillText("𝄞", 52, 108);
    ctx.fillText("𝄢", 52, 215);

    const colStart = 120;
    const colSpan = (w - colStart - 40) / chords.length;
    const vCols = ["#1e5f74", "#9c6a1f", "#6b3fa0", "#b84a27"];

    const badIndices = new Set(violations.filter((v) => v.type.includes("Parallel") || v.type.includes("Crossing")).map((v) => v.index));

    // Voice trajectories
    for (let v = 0; v < 4; v++) {
      const isTreble = v >= 2;
      ctx.strokeStyle = vCols[v] + "99";
      ctx.lineWidth = 2;
      ctx.beginPath();
      chords.forEach((c, idx) => {
        const x = colStart + (idx + 0.5) * colSpan;
        const { y } = midiToStaffY(c[v], isTreble);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Highlight bad transitions
    badIndices.forEach((idx) => {
      const x = colStart + idx * colSpan;
      ctx.fillStyle = "rgba(180, 35, 24, 0.14)";
      ctx.fillRect(x, 42, colSpan, 216);
      ctx.strokeStyle = "#b42318";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, 42, colSpan, 216);
    });

    // Noteheads
    chords.forEach((c, idx) => {
      const x = colStart + (idx + 0.5) * colSpan;
      if (idx === activeIdx) {
        ctx.fillStyle = isDark ? "rgba(86,180,207,0.16)" : "rgba(30,95,116,0.12)";
        ctx.fillRect(colStart + idx * colSpan, 34, colSpan, 232);
      }
      c.forEach((m, v) => {
        const isTreble = v >= 2;
        const { y, sharp } = midiToStaffY(m, isTreble);
        ctx.fillStyle = vCols[v];
        ctx.beginPath();
        ctx.ellipse(x, y, 7.5, 5.5, -0.25, 0, Math.PI * 2);
        ctx.fill();
        if (sharp) {
          ctx.font = "700 12px sans-serif";
          ctx.fillText("♯", x - 16, y + 4);
        }
      });
      ctx.fillStyle = isDark ? "#f1ece2" : "#181c24";
      ctx.font = "700 11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(`Beat ${idx + 1}`, x, 266);
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const canvas = document.getElementById("cp-staff-canvas");
    const gridEl = document.getElementById("cp-voice-grid");
    const metricsEl = document.getElementById("cp-live-metrics");
    const flagsEl = document.getElementById("cp-flags-list");
    const compChartEl = document.getElementById("cp-corpus-chart");
    const playBtn = document.getElementById("cp-play");
    const fixBtn = document.getElementById("cp-autofix");
    const presetBtns = document.querySelectorAll("[data-cp-preset]");

    if (!canvas || !gridEl) return;

    let chords = PRESETS.p5_trap.chords.map((c) => [...c]);
    let resultsData = null;

    function updateAndRender(playBeat = -1) {
      const slices = chords.map((midis, idx) => ({ offset: idx * 1.4, measure: idx + 1, dur: 1.35, midis }));
      const audit = window.CantusTheory.auditVoiceLeading(slices, 0, "major");

      drawGrandStaff(canvas, chords, audit.violations, playBeat);

      // Voice pitch stepper matrix
      const vLabels = ["Soprano", "Alto", "Tenor", "Bass"];
      const vIndices = [3, 2, 1, 0];
      gridEl.innerHTML = "";

      const tbl = document.createElement("table");
      tbl.innerHTML = `<thead><tr><th>Voice</th>${chords.map((_, i) => `<th class="num">Beat ${i + 1}</th>`).join("")}</tr></thead>`;
      const tbody = document.createElement("tbody");
      vIndices.forEach((vIdx, rowNum) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${vLabels[rowNum]}</strong></td>`;
        chords.forEach((ch, cIdx) => {
          const td = document.createElement("td");
          td.className = "num";
          td.innerHTML = `
            <div style="display:inline-flex; align-items:center; gap:0.25rem;">
              <button class="btn btn-sm" type="button" data-dn="${cIdx},${vIdx}" aria-label="Lower ${vLabels[rowNum]} beat ${cIdx + 1}">−</button>
              <span class="mono" style="min-width:2.3rem; text-align:center;">${window.CantusTheory.midiToName(ch[vIdx])}</span>
              <button class="btn btn-sm" type="button" data-up="${cIdx},${vIdx}" aria-label="Raise ${vLabels[rowNum]} beat ${cIdx + 1}">+</button>
            </div>
          `;
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      tbl.appendChild(tbody);
      gridEl.appendChild(tbl);

      gridEl.querySelectorAll("[data-up]").forEach((b) => {
        b.addEventListener("click", () => {
          const [ci, vi] = b.getAttribute("data-up").split(",").map(Number);
          chords[ci][vi] = Math.min(84, chords[ci][vi] + 1);
          updateAndRender();
          window.CantusAudio.playChord(chords[ci], 0.65, "organ");
        });
      });
      gridEl.querySelectorAll("[data-dn]").forEach((b) => {
        b.addEventListener("click", () => {
          const [ci, vi] = b.getAttribute("data-dn").split(",").map(Number);
          chords[ci][vi] = Math.max(36, chords[ci][vi] - 1);
          updateAndRender();
          window.CantusAudio.playChord(chords[ci], 0.65, "organ");
        });
      });

      if (metricsEl) {
        metricsEl.innerHTML = `
          <span class="badge ${audit.p5Count === 0 ? "badge-sage" : "badge-danger"}">∥5ths: ${audit.p5Count}</span>
          <span class="badge ${audit.p8Count === 0 ? "badge-sage" : "badge-danger"}">∥8ves: ${audit.p8Count}</span>
          <span class="badge ${audit.crossingCount === 0 ? "badge-sage" : "badge-danger"}">Crossings: ${audit.crossingCount}</span>
          <span class="badge badge-teal">Contrary: ${(audit.contraryRate * 100).toFixed(0)}%</span>
          <span class="badge badge-ochre">VL L1: ${audit.meanVL.toFixed(2)} semi</span>
        `;
      }

      if (flagsEl) {
        if (!audit.violations.length) {
          flagsEl.innerHTML = `<div class="callout" style="margin:0;"><strong>Clean Counterpoint:</strong> Zero parallel fifths, parallel octaves, voice crossings, or excessive upper-voice spacing!</div>`;
        } else {
          flagsEl.innerHTML = audit.violations
            .map((v) => `<div style="margin-bottom:0.35rem;"><span class="badge badge-danger">Beat ${v.measure} · ${v.type}</span> <span class="small">${v.detail}</span></div>`)
            .join("");
        }
      }

      renderCorpusBench(audit);
    }

    function renderCorpusBench(userAudit) {
      if (!compChartEl || !window.d3 || !resultsData?.theory?.vl_composer_summary) return;
      compChartEl.innerHTML = "";
      const comps = resultsData.theory.vl_composer_summary.filter((c) =>
        ["Trecento Masters", "Giovanni Pierluigi da Palestrina", "Claudio Monteverdi", "Johann Sebastian Bach", "Ludwig van Beethoven"].includes(c.composer)
      );
      const data = [
        { name: "Your Phrase", p5: userAudit.parallelFifthsPer100, contrary: userAudit.contraryRate * 100, isUser: true },
        ...comps.map((c) => ({
          name: c.composer.split(" ").slice(-1)[0],
          p5: c.parallel_fifths_per_100.mean,
          contrary: c.contrary_rate.mean * 100,
          isUser: false,
        })),
      ];

      const w = 520, h = 220, m = { top: 18, right: 18, bottom: 32, left: 96 };
      const svg = d3.select(compChartEl).append("svg").attr("viewBox", `0 0 ${w} ${h}`);
      const xMax = Math.max(15, ...data.map((d) => d.p5));
      const x = d3.scaleLinear().domain([0, xMax]).range([m.left, w - m.right]);
      const y = d3.scaleBand().domain(data.map((d) => d.name)).range([m.top, h - m.bottom]).padding(0.28);
      const axisCol = getComputedStyle(document.documentElement).getPropertyValue("--color-ink-muted").trim() || "#525a69";

      svg.append("g").attr("transform", `translate(0,${h - m.bottom})`).call(d3.axisBottom(x).ticks(5)).attr("color", axisCol);
      svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y)).attr("color", axisCol);

      svg
        .selectAll("rect")
        .data(data)
        .join("rect")
        .attr("x", m.left)
        .attr("y", (d) => y(d.name))
        .attr("width", (d) => Math.max(2, x(d.p5) - m.left))
        .attr("height", y.bandwidth())
        .attr("rx", 4)
        .attr("fill", (d) => (d.isUser ? "var(--color-accent)" : "var(--color-teal)"));

      svg
        .selectAll("text.val")
        .data(data)
        .join("text")
        .attr("x", (d) => x(d.p5) + 5)
        .attr("y", (d) => y(d.name) + y.bandwidth() / 2 + 4)
        .attr("fill", axisCol)
        .style("font-size", "10.5px")
        .text((d) => `${d.p5.toFixed(2)}`);
    }

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-cp-preset");
        if (PRESETS[key]) {
          chords = PRESETS[key].chords.map((c) => [...c]);
          updateAndRender();
        }
      });
    });

    fixBtn?.addEventListener("click", () => {
      // Re-label current chords and run strict DP SATB solver!
      const labels = chords.map((midis) => window.CantusTheory.labelPitchSet(midis.map((m) => m % 12), midis[0] % 12, 0, "major"));
      const fixed = window.CantusTheory.voiceLeadSATB(labels, 0, "major", true);
      chords = fixed.map((s) => [...s.midis]);
      updateAndRender();
    });

    playBtn?.addEventListener("click", () => {
      const seq = chords.map((midis, idx) => ({ offset: idx * 1.15, dur: 1.1, midis }));
      window.CantusAudio.playSequence(seq, 88, "organ", (idx) => updateAndRender(idx), () => updateAndRender(-1));
    });

    window.addEventListener("themechange", () => updateAndRender());

    resultsData = window.LabResults || (await window.CantusLab.hydrateResults());
    updateAndRender();
  });
})();
