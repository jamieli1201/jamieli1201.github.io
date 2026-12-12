/* Hub page: Interactive Hero Tonnetz + 1-click Era Cadence Audio Preview */
(function () {
  const HERO_PRESETS = {
    "Medieval/Renaissance": {
      label: "Renaissance Modal Cadence (Palestrina / Goudimel)",
      key: "F major / Lydian",
      tonic: 5,
      mode: "major",
      timbre: "organ",
      bpm: 78,
      chords: ["I", "IV", "ii6", "V", "I"],
      note: "Pure triadic sonorities, 0.0% seventh chords in the Goudimel corpus, and 0.04 parallel 5ths per 100 voice pairs across 1,318 Palestrina movements.",
    },
    Baroque: {
      label: "Baroque Chorale Circle-of-Fifths (J.S. Bach)",
      key: "G major",
      tonic: 7,
      mode: "major",
      timbre: "harpsichord",
      bpm: 88,
      chords: ["I", "vi", "ii6", "V7/V", "V7", "I"],
      note: "Dense local tonicizations (7.75 modulations per 100 chords) and active 4-voice dissonance (43.5% of Bach chorale slices contain 2nds, 7ths, or tritones).",
    },
    Classical: {
      label: "Classical Teleological Cadence (Mozart / Beethoven)",
      key: "C major",
      tonic: 0,
      mode: "major",
      timbre: "piano",
      bpm: 102,
      chords: ["I", "IV", "ii6", "Cad64", "V7", "I"],
      note: "Strongest one-way tonal syntax (only 1.13 Dominant → Predominant retrogressions per 100 transitions) paired with crisp seventh-chord drive (28.8%).",
    },
    Romantic: {
      label: "Romantic Chromatic Mediant & Aug-6th (Schubert / Chopin)",
      key: "A minor",
      tonic: 9,
      mode: "minor",
      timbre: "strings",
      bpm: 78,
      chords: ["i", "bVI", "N6", "Ger+6", "Cad64", "V7", "I"],
      note: "Expands chromaticism (17.4%) and chordal sevenths (35.6%) with deceptive mediant shifts (bVI) and Picardy resolutions.",
    },
    "Early Modern": {
      label: "Early Modern Extended Seventh Color (Debussy / Ragtime)",
      key: "Eb major",
      tonic: 3,
      mode: "major",
      timbre: "piano",
      bpm: 92,
      chords: ["I7", "vi7", "ii7", "V7/ii", "V7", "bVI7", "I7"],
      note: "Highest chord vocabulary entropy (4.44 bits) and seventh-chord density (43.4%), loosening classical circle-of-fifths gravity.",
    },
  };

  function pcCoord(pc, cx, cy, scale) {
    // Project pitch classes onto a compact Tonnetz / Harmonic torus embedding on canvas
    // Fifths axis (pc * 7 % 12) horizontally, minor/major third vertically
    const fifthIndex = (pc * 7) % 12; // C=0, G=1, D=2, ...
    const angle = (fifthIndex / 12) * Math.PI * 2 - Math.PI / 2;
    const r = scale * (fifthIndex % 2 === 0 ? 1.0 : 0.78);
    return {
      x: cx + Math.cos(angle) * r,
      y: cy + Math.sin(angle) * r,
      pc,
    };
  }

  function drawHeroTonnetz(canvas, activePcs, activeTriad, rootPc, eraColor) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const bg = isDark ? "#131720" : "#FAF6EE";
    const gridCol = isDark ? "rgba(241,236,226,0.09)" : "rgba(24,28,36,0.09)";
    const textCol = isDark ? "#F1ECE2" : "#181C24";
    const mutedCol = isDark ? "#9CA5B4" : "#646D7E";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2;
    const scale = Math.min(w, h) * 0.36;

    // Nodes in 4x3 Tonnetz grid wrapped neatly in center
    const pts = [];
    for (let pc = 0; pc < 12; pc++) pts.push(pcCoord(pc, cx, cy, scale));

    // Draw background Circle-of-Fifths + Major-Third lattice links
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1.2;
    for (let pc = 0; pc < 12; pc++) {
      const p0 = pts[pc];
      const p5 = pts[(pc + 7) % 12];
      const p3 = pts[(pc + 4) % 12];
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p5.x, p5.y);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p3.x, p3.y);
      ctx.stroke();
    }

    // Highlight active chord polygon
    if (activePcs && activePcs.length >= 3) {
      const polyPts = activePcs.map((pc) => pts[pc]);
      // Sort around centroid for clean polygon
      const mx = polyPts.reduce((a, b) => a + b.x, 0) / polyPts.length;
      const my = polyPts.reduce((a, b) => a + b.y, 0) / polyPts.length;
      polyPts.sort((a, b) => Math.atan2(a.y - my, a.x - mx) - Math.atan2(b.y - my, b.x - mx));

      ctx.save();
      ctx.fillStyle = eraColor + "33";
      ctx.strokeStyle = eraColor;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      polyPts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Draw nodes
    const activeSet = new Set(activePcs || []);
    pts.forEach((pt) => {
      const isAct = activeSet.has(pt.pc);
      const isRoot = pt.pc === rootPc;
      const rad = isRoot ? 20 : isAct ? 17 : 13;

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, rad, 0, Math.PI * 2);
      ctx.fillStyle = isRoot ? eraColor : isAct ? (isDark ? "#2A3447" : "#FFFDF9") : (isDark ? "#1C222E" : "#F0EBE1");
      ctx.fill();
      ctx.lineWidth = isAct ? 2.4 : 1;
      ctx.strokeStyle = isAct ? eraColor : (isDark ? "#384254" : "#CBC3B5");
      ctx.stroke();

      ctx.fillStyle = isRoot ? "#FFFFFF" : isAct ? textCol : mutedCol;
      ctx.font = `${isAct ? "700" : "500"} 12px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(window.CantusTheory.pcToName(pt.pc), pt.x, pt.y + 0.5);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    const canvas = document.getElementById("hero-tonnetz");
    const strip = document.getElementById("hero-chord-strip");
    const noteEl = document.getElementById("hero-era-note");
    const titleEl = document.getElementById("hero-era-title");
    const playBtn = document.getElementById("hero-play-btn");
    const eraBtns = document.querySelectorAll("[data-hero-era]");
    if (!canvas || !strip) return;

    let currentEra = "Classical";
    let voicedSteps = [];

    function loadPreset(era) {
      currentEra = era;
      window.CantusAudio.stopAll();
      eraBtns.forEach((b) => {
        const active = b.getAttribute("data-hero-era") === era;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", active ? "true" : "false");
      });

      const preset = HERO_PRESETS[era];
      titleEl.textContent = `${preset.label} · ${preset.key}`;
      noteEl.textContent = preset.note;

      const satb = window.CantusTheory.voiceLeadSATB(preset.chords, preset.tonic, preset.mode, true);
      voicedSteps = satb.map((s, idx) => ({ ...s, offset: idx * 1.2, dur: 1.15 }));

      strip.innerHTML = "";
      voicedSteps.forEach((st, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chord-chip";
        chip.innerHTML = `<span class="rn">${st.rn}</span><span class="notes">${st.midis.map(window.CantusTheory.midiToName).join(" ")}</span>`;
        chip.addEventListener("click", () => {
          highlightStep(idx);
          window.CantusAudio.playChord(st.midis, 0.9, preset.timbre);
        });
        strip.appendChild(chip);
      });

      highlightStep(0);
    }

    function highlightStep(idx) {
      const chips = [...strip.querySelectorAll(".chord-chip")];
      chips.forEach((c, i) => c.classList.toggle("playing", i === idx));
      const st = voicedSteps[idx];
      if (!st) return;
      const color = window.CantusLab.ERA_COLORS[currentEra] || "#B84A27";
      drawHeroTonnetz(canvas, st.pcs, true, st.pcs[0], color);
    }

    eraBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        loadPreset(btn.getAttribute("data-hero-era"));
        playCurrent();
      });
    });

    function playCurrent() {
      const preset = HERO_PRESETS[currentEra];
      window.CantusAudio.playSequence(
        voicedSteps,
        preset.bpm,
        preset.timbre,
        (idx) => highlightStep(idx),
        () => {}
      );
    }

    if (playBtn) {
      playBtn.addEventListener("click", playCurrent);
    }

    window.addEventListener("themechange", () => highlightStep(0));
    loadPreset("Classical");
  });
})();
