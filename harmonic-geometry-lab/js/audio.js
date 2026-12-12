/* Polyphonic Web Audio Synthesizer for Cantus & Lattice */
(function () {
  let ctx = null;
  let masterGain = null;
  let activeNodes = [];
  let timerIds = [];

  function ensureContext() {
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      ctx = new AC();
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -16;
      comp.knee.value = 18;
      comp.ratio.value = 4;
      comp.attack.value = 0.005;
      comp.release.value = 0.15;

      masterGain = ctx.createGain();
      masterGain.gain.value = 0.72;
      masterGain.connect(comp);
      comp.connect(ctx.destination);
    }
    if (ctx.state === "suspended") {
      ctx.resume();
    }
    return ctx;
  }

  function midiToFreq(midi) {
    return 440 * Math.pow(2, (midi - 69) / 12);
  }

  function playNote(midi, startTime, durSec, timbre = "piano", voiceIdx = 0, totalVoices = 4) {
    const audio = ensureContext();
    if (!audio) return;
    const freq = midiToFreq(midi);
    const noteGain = audio.createGain();
    const filter = audio.createBiquadFilter();
    filter.type = "lowpass";

    // Subtle stereo spread across SATB voices (bass center-left, soprano center-right)
    const pan = audio.createStereoPanner ? audio.createStereoPanner() : null;
    if (pan && totalVoices > 1) {
      const norm = (voiceIdx / (totalVoices - 1)) * 2 - 1;
      pan.pan.setValueAtTime(norm * 0.35, startTime);
    }

    const oscs = [];
    const peak = 0.18 / Math.sqrt(Math.max(1, totalVoices));

    if (timbre === "harpsichord") {
      const o1 = audio.createOscillator();
      const o2 = audio.createOscillator();
      o1.type = "sawtooth";
      o2.type = "triangle";
      o1.frequency.setValueAtTime(freq, startTime);
      o2.frequency.setValueAtTime(freq * 2, startTime);
      const g2 = audio.createGain();
      g2.gain.value = 0.25;
      o1.connect(filter);
      o2.connect(g2);
      g2.connect(filter);
      oscs.push(o1, o2);

      filter.frequency.setValueAtTime(Math.min(5500, freq * 7), startTime);
      filter.frequency.exponentialRampToValueAtTime(Math.max(600, freq * 2.2), startTime + Math.min(durSec, 0.8));
      noteGain.gain.setValueAtTime(0.0001, startTime);
      noteGain.gain.linearRampToValueAtTime(peak * 1.15, startTime + 0.008);
      noteGain.gain.exponentialRampToValueAtTime(peak * 0.32, startTime + Math.min(durSec * 0.7, 0.45));
      noteGain.gain.exponentialRampToValueAtTime(0.0001, startTime + durSec + 0.08);
    } else if (timbre === "strings") {
      const o1 = audio.createOscillator();
      const o2 = audio.createOscillator();
      o1.type = "sawtooth";
      o2.type = "sawtooth";
      o1.frequency.setValueAtTime(freq * 0.9985, startTime);
      o2.frequency.setValueAtTime(freq * 1.0015, startTime);
      o1.connect(filter);
      o2.connect(filter);
      oscs.push(o1, o2);

      filter.frequency.setValueAtTime(Math.min(3400, freq * 4.5), startTime);
      const atk = Math.min(0.08, durSec * 0.25);
      noteGain.gain.setValueAtTime(0.0001, startTime);
      noteGain.gain.linearRampToValueAtTime(peak * 0.82, startTime + atk);
      noteGain.gain.setValueAtTime(peak * 0.75, startTime + Math.max(atk, durSec - 0.06));
      noteGain.gain.exponentialRampToValueAtTime(0.0001, startTime + durSec + 0.14);
    } else if (timbre === "organ") {
      const o1 = audio.createOscillator();
      const o2 = audio.createOscillator();
      o1.type = "sine";
      o2.type = "triangle";
      o1.frequency.setValueAtTime(freq, startTime);
      o2.frequency.setValueAtTime(freq * 2, startTime);
      const g2 = audio.createGain();
      g2.gain.value = 0.28;
      o1.connect(filter);
      o2.connect(g2);
      g2.connect(filter);
      oscs.push(o1, o2);

      filter.frequency.setValueAtTime(Math.min(4000, freq * 5), startTime);
      noteGain.gain.setValueAtTime(0.0001, startTime);
      noteGain.gain.linearRampToValueAtTime(peak * 0.88, startTime + 0.035);
      noteGain.gain.setValueAtTime(peak * 0.85, startTime + Math.max(0.04, durSec - 0.04));
      noteGain.gain.exponentialRampToValueAtTime(0.0001, startTime + durSec + 0.08);
    } else {
      // Warm Piano / Forte-piano default
      const o1 = audio.createOscillator();
      const o2 = audio.createOscillator();
      o1.type = "triangle";
      o2.type = "sine";
      o1.frequency.setValueAtTime(freq, startTime);
      o2.frequency.setValueAtTime(freq * 2, startTime);
      const g2 = audio.createGain();
      g2.gain.value = 0.22;
      o1.connect(filter);
      o2.connect(g2);
      g2.connect(filter);
      oscs.push(o1, o2);

      filter.frequency.setValueAtTime(Math.min(4200, freq * 6), startTime);
      filter.frequency.exponentialRampToValueAtTime(Math.max(480, freq * 2.1), startTime + Math.min(durSec, 0.9));
      noteGain.gain.setValueAtTime(0.0001, startTime);
      noteGain.gain.linearRampToValueAtTime(peak * 1.15, startTime + 0.012);
      noteGain.gain.exponentialRampToValueAtTime(peak * 0.45, startTime + Math.min(durSec * 0.65, 0.55));
      noteGain.gain.exponentialRampToValueAtTime(0.0001, startTime + durSec + 0.14);
    }

    filter.connect(noteGain);
    if (pan) {
      noteGain.connect(pan);
      pan.connect(masterGain);
    } else {
      noteGain.connect(masterGain);
    }

    const stopAt = startTime + durSec + 0.18;
    oscs.forEach((o) => {
      o.start(startTime);
      o.stop(stopAt);
      activeNodes.push(o);
    });
  }

  function playChord(midis, durSec = 0.85, timbre = "piano") {
    const audio = ensureContext();
    if (!audio || !midis || !midis.length) return;
    const now = audio.currentTime + 0.02;
    midis.forEach((m, i) => playNote(m, now, durSec, timbre, i, midis.length));
  }

  function stopAll() {
    timerIds.forEach((id) => clearTimeout(id));
    timerIds = [];
    activeNodes.forEach((o) => {
      try { o.stop(); } catch (_) {}
    });
    activeNodes = [];
  }

  function playSequence(steps, bpm = 90, timbre = "piano", onStep = null, onDone = null) {
    stopAll();
    const audio = ensureContext();
    if (!audio || !steps || !steps.length) return;
    const secPerBeat = 60 / Math.max(30, bpm);
    const t0 = audio.currentTime + 0.05;
    let maxEnd = 0;

    steps.forEach((st, idx) => {
      const startSec = (st.offset !== undefined ? st.offset : idx) * secPerBeat;
      const durSec = Math.max(0.18, (st.dur || 1.0) * secPerBeat * 0.94);
      const midis = st.midis || [];
      midis.forEach((m, vIdx) => playNote(m, t0 + startSec, durSec, timbre, vIdx, midis.length));
      maxEnd = Math.max(maxEnd, startSec + durSec);

      if (onStep) {
        const tid = setTimeout(() => onStep(idx, st), Math.max(0, startSec * 1000));
        timerIds.push(tid);
      }
    });

    if (onDone) {
      const doneId = setTimeout(() => onDone(), (maxEnd + 0.15) * 1000);
      timerIds.push(doneId);
    }
  }

  window.CantusAudio = {
    playChord,
    playSequence,
    stopAll,
    midiToFreq,
  };
})();
