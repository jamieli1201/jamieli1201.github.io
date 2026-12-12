/* Interactive Tool 2: Style-Conditioned Markov Composer + Viterbi DP SATB Voice-Leader + MIDI/MusicXML Exporter */
(function () {
  function sampleWeighted(distList, temperature = 1.0) {
    if (!distList || !distList.length) return "I";
    const temp = Math.max(0.25, temperature);
    const weights = distList.map(([, p]) => Math.pow(Math.max(1e-5, p), 1 / temp));
    const total = weights.reduce((a, b) => a + b, 0) || 1;
    let r = Math.random() * total;
    for (let i = 0; i < distList.length; i++) {
      r -= weights[i];
      if (r <= 0) return distList[i][0];
    }
    return distList[0][0];
  }

  function generateProgression(styleObj, len, cadenceType, temp, mode) {
    const seq = [];
    const tonicTok = mode === "minor" ? "i" : "I";
    const startTok = styleObj?.starts?.length ? sampleWeighted(styleObj.starts, temp * 0.7) : tonicTok;
    seq.push(startTok);

    const bodyLen = Math.max(2, len - 2);
    while (seq.length < bodyLen) {
      const prev1 = seq[seq.length - 1];
      const prev2 = seq.length >= 2 ? seq[seq.length - 2] : null;
      const triKey = prev2 ? `${prev2}|${prev1}` : null;
      let dist = (triKey && styleObj?.trigrams?.[triKey]) || styleObj?.bigrams?.[prev1];
      if (!dist || !dist.length) {
        dist = Object.entries(styleObj?.unigrams || { I: 0.4, IV: 0.25, V7: 0.25, vi: 0.1 });
      }
      // Avoid immediate exact chord repetition too often
      const filtered = dist.filter(([c]) => c !== prev1);
      const next = sampleWeighted(filtered.length ? filtered : dist, temp);
      seq.push(next);
    }

    // Apply requested cadence closure
    if (cadenceType === "PAC") {
      seq.push("V7", tonicTok);
    } else if (cadenceType === "HC") {
      seq.push(mode === "minor" ? "iv" : "ii6", "V");
    } else if (cadenceType === "DC") {
      seq.push("V7", mode === "minor" ? "VI" : "vi");
    } else {
      seq.push(mode === "minor" ? "iv" : "IV", tonicTok);
    }
    return seq.slice(0, len);
  }

  function drawPianoRoll(canvas, voicedSteps, activeIdx = -1) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = isDark ? "#12161f" : "#faf6ee";
    ctx.fillRect(0, 0, w, h);

    if (!voicedSteps.length) return;
    const padL = 44, padR = 16, padT = 24, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const minMidi = 38, maxMidi = 84;

    const yForMidi = (m) => padT + plotH * (1 - (m - minMidi) / (maxMidi - minMidi));
    const colW = plotW / voicedSteps.length;

    // Horizontal pitch guides (C3, C4, C5)
    [48, 60, 72].forEach((m) => {
      const y = yForMidi(m);
      ctx.strokeStyle = isDark ? "rgba(241,236,226,0.12)" : "rgba(24,28,36,0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = isDark ? "#8e97a8" : "#626a7a";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText(window.CantusTheory.midiToName(m), padL - 6, y + 4);
    });

    const voiceColors = ["#1e5f74", "#9c6a1f", "#6b3fa0", "#b84a27"];

    // Voice-leading connecting splines
    for (let v = 0; v < 4; v++) {
      ctx.strokeStyle = voiceColors[v] + "88";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      voicedSteps.forEach((st, idx) => {
        const x = padL + (idx + 0.5) * colW;
        const y = yForMidi(st.midis[v]);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Active column highlight + note bars
    voicedSteps.forEach((st, idx) => {
      const x0 = padL + idx * colW + 4;
      const bw = Math.max(12, colW - 8);
      if (idx === activeIdx) {
        ctx.fillStyle = isDark ? "rgba(228,113,74,0.14)" : "rgba(184,74,39,0.11)";
        ctx.fillRect(padL + idx * colW, padT, colW, plotH);
      }
      st.midis.forEach((m, v) => {
        const y = yForMidi(m);
        ctx.fillStyle = voiceColors[v];
        ctx.beginPath();
        ctx.roundRect(x0, y - 5, bw, 10, 4);
        ctx.fill();
      });
      ctx.fillStyle = idx === activeIdx ? (isDark ? "#e4714a" : "#b84a27") : (isDark ? "#f1ece2" : "#181c24");
      ctx.font = "700 12px Georgia, serif";
      ctx.textAlign = "center";
      ctx.fillText(st.rn, padL + (idx + 0.5) * colW, h - 12);
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const styleSel = document.getElementById("comp-style");
    const tonicSel = document.getElementById("comp-tonic");
    const modeSel = document.getElementById("comp-mode");
    const lenSel = document.getElementById("comp-len");
    const cadSel = document.getElementById("comp-cadence");
    const tempRange = document.getElementById("comp-temp");
    const tempVal = document.getElementById("comp-temp-val");
    const strictChk = document.getElementById("comp-strict");
    const timbreSel = document.getElementById("comp-timbre");
    const bpmRange = document.getElementById("comp-bpm");
    const bpmVal = document.getElementById("comp-bpm-val");
    const genBtn = document.getElementById("comp-generate");
    const playBtn = document.getElementById("comp-play");
    const stopBtn = document.getElementById("comp-stop");
    const textInput = document.getElementById("comp-prog-text");
    const reharmBtn = document.getElementById("comp-reharm");
    const dlMidiBtn = document.getElementById("comp-dl-midi");
    const dlXmlBtn = document.getElementById("comp-dl-xml");
    const canvas = document.getElementById("comp-piano-roll");
    const strip = document.getElementById("comp-chord-strip");
    const statsEl = document.getElementById("comp-vl-stats");

    if (!canvas) return;

    let markovData = null;
    let currentRNs = ["I", "vi", "IV", "ii6", "V7/V", "Cad64", "V7", "I"];
    let voicedSteps = [];

    function runVoiceLeadingAndRender() {
      const tonic = parseInt(tonicSel.value, 10) || 0;
      const mode = modeSel.value;
      const strict = !!strictChk.checked;

      const satb = window.CantusTheory.voiceLeadSATB(currentRNs, tonic, mode, strict);
      voicedSteps = satb.map((s, idx) => ({ ...s, offset: idx * 2, dur: 1.9 }));
      if (textInput) textInput.value = currentRNs.join(" ");

      const audit = window.CantusTheory.auditVoiceLeading(voicedSteps, tonic, mode);
      if (statsEl) {
        statsEl.innerHTML = `
          <span class="badge badge-teal">L1: ${audit.meanVL.toFixed(2)} semi/voice</span>
          <span class="badge badge-sage">Contrary: ${(audit.contraryRate * 100).toFixed(0)}%</span>
          <span class="badge ${audit.p5Count === 0 ? "badge-sage" : "badge-danger"}">∥5ths: ${audit.p5Count}</span>
          <span class="badge ${audit.p8Count === 0 ? "badge-sage" : "badge-danger"}">∥8ves: ${audit.p8Count}</span>
        `;
      }

      strip.innerHTML = "";
      voicedSteps.forEach((st, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chord-chip";
        chip.innerHTML = `<span class="rn">${st.rn}</span><span class="notes">${st.midis.map(window.CantusTheory.midiToName).join(" ")}</span>`;
        chip.addEventListener("click", () => {
          drawPianoRoll(canvas, voicedSteps, idx);
          [...strip.querySelectorAll(".chord-chip")].forEach((c, i) => c.classList.toggle("playing", i === idx));
          window.CantusAudio.playChord(st.midis, 0.95, timbreSel.value);
        });
        strip.appendChild(chip);
      });

      drawPianoRoll(canvas, voicedSteps, -1);
    }

    function generateNew() {
      window.CantusAudio.stopAll();
      const style = styleSel.value;
      const mode = modeSel.value;
      const key = `${style}::${mode}`;
      const styleObj = markovData?.styles?.[key] || markovData?.styles?.[`${style}::major`] || markovData?.styles?.["Baroque::major"];
      const len = parseInt(lenSel.value, 10) || 8;
      const temp = parseFloat(tempRange.value) || 1.0;
      currentRNs = generateProgression(styleObj, len, cadSel.value, temp, mode);
      runVoiceLeadingAndRender();
    }

    tempRange?.addEventListener("input", () => { tempVal.textContent = parseFloat(tempRange.value).toFixed(2); });
    bpmRange?.addEventListener("input", () => { bpmVal.textContent = bpmRange.value; });
    strictChk?.addEventListener("change", runVoiceLeadingAndRender);
    tonicSel?.addEventListener("change", runVoiceLeadingAndRender);
    modeSel?.addEventListener("change", () => {
      if (modeSel.value === "minor" && currentRNs[0] === "I") generateNew();
      else runVoiceLeadingAndRender();
    });
    genBtn?.addEventListener("click", generateNew);
    reharmBtn?.addEventListener("click", () => {
      const tokens = (textInput.value || "").trim().split(/[\s,]+/).filter(Boolean);
      if (tokens.length >= 2) {
        currentRNs = tokens.slice(0, 16);
        runVoiceLeadingAndRender();
      }
    });
    playBtn?.addEventListener("click", () => {
      const bpm = parseInt(bpmRange.value, 10) || 92;
      window.CantusAudio.playSequence(
        voicedSteps,
        bpm,
        timbreSel.value,
        (idx) => {
          drawPianoRoll(canvas, voicedSteps, idx);
          [...strip.querySelectorAll(".chord-chip")].forEach((c, i) => c.classList.toggle("playing", i === idx));
        },
        () => drawPianoRoll(canvas, voicedSteps, -1)
      );
    });
    stopBtn?.addEventListener("click", () => {
      window.CantusAudio.stopAll();
      drawPianoRoll(canvas, voicedSteps, -1);
    });

    dlMidiBtn?.addEventListener("click", () => {
      const blob = window.CantusIO.exportMIDIBlob(voicedSteps, parseInt(bpmRange.value, 10) || 92);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "cantus_progression.mid";
      a.click();
      URL.revokeObjectURL(url);
    });

    dlXmlBtn?.addEventListener("click", () => {
      const xml = window.CantusIO.exportMusicXMLString(
        voicedSteps,
        `${styleSel.value} Progression`,
        `${window.CantusTheory.pcToName(parseInt(tonicSel.value, 10))} ${modeSel.value}`
      );
      const blob = new Blob([xml], { type: "application/vnd.recordare.musicxml+xml" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "cantus_progression.musicxml";
      a.click();
      URL.revokeObjectURL(url);
    });

    window.addEventListener("themechange", () => drawPianoRoll(canvas, voicedSteps, -1));

    try {
      markovData = await window.CantusLab.loadJSON("data/web_markov.json");
      const uniqueStyles = [...new Set(Object.values(markovData.styles).map((s) => s.style))];
      styleSel.innerHTML = uniqueStyles
        .map((s) => `<option value="${s}" ${s === "Johann Sebastian Bach" ? "selected" : ""}>${s}</option>`)
        .join("");
      generateNew();
    } catch (e) {
      console.error("Failed loading Markov weights:", e);
      runVoiceLeadingAndRender();
    }
  });
})();
