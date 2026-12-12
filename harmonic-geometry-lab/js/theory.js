/* Client-side Music Theory, Roman-Numeral Parser, DP SATB Voice-Leader, Counterpoint Auditor, and ML Inference */
(function () {
  const PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
  const SCALE_MAJOR = [0, 2, 4, 5, 7, 9, 11];
  const SCALE_MINOR = [0, 2, 3, 5, 7, 8, 10];
  const KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
  const KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

  function midiToName(midi) {
    const oct = Math.floor(midi / 12) - 1;
    return `${PC_NAMES[((midi % 12) + 12) % 12]}${oct}`;
  }

  function pcToName(pc) {
    return PC_NAMES[((pc % 12) + 12) % 12];
  }

  function noteStrToPc(str) {
    const m = String(str || "").trim().match(/^([A-Ga-g])([#b+-]?)/);
    if (!m) return null;
    const base = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m[1].toUpperCase()];
    if (base === undefined) return null;
    let acc = 0;
    if (m[2] === "#") acc = 1;
    else if (m[2] === "b" || m[2] === "-") acc = -1;
    return (base + acc + 12) % 12;
  }

  function shannonEntropy(counts) {
    const sum = counts.reduce((a, b) => a + b, 0);
    if (sum <= 0) return 0;
    let h = 0;
    for (const c of counts) {
      if (c > 0) {
        const p = c / sum;
        h -= p * Math.log2(p);
      }
    }
    return h;
  }

  function estimateKeyKS(pcWeights) {
    const arr = pcWeights.slice(0, 12);
    const total = arr.reduce((a, b) => a + b, 0);
    if (total <= 0) return { tonicPc: 0, mode: "major", label: "C major", r: 0 };

    function corr(x, y) {
      const mx = x.reduce((a, b) => a + b, 0) / 12;
      const my = y.reduce((a, b) => a + b, 0) / 12;
      let num = 0, dx = 0, dy = 0;
      for (let i = 0; i < 12; i++) {
        const vx = x[i] - mx;
        const vy = y[i] - my;
        num += vx * vy;
        dx += vx * vx;
        dy += vy * vy;
      }
      return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
    }

    let bestR = -2, bestTonic = 0, bestMode = "major";
    for (let shift = 0; shift < 12; shift++) {
      const rot = [];
      for (let i = 0; i < 12; i++) rot.push(arr[(i + shift) % 12]);
      const rmaj = corr(rot, KS_MAJOR);
      const rmin = corr(rot, KS_MINOR);
      if (rmaj > bestR) { bestR = rmaj; bestTonic = shift; bestMode = "major"; }
      if (rmin > bestR) { bestR = rmin; bestTonic = shift; bestMode = "minor"; }
    }
    return {
      tonicPc: bestTonic,
      mode: bestMode,
      label: `${pcToName(bestTonic)} ${bestMode}`,
      r: Math.max(0, bestR),
    };
  }

  const ROMAN_DEG = { i: 0, ii: 1, iii: 2, iv: 3, v: 4, vi: 5, vii: 6 };

  function parseSingleRN(token, tonicPc, mode) {
    const fig = token.trim();
    if (!fig) return null;

    if (/^Cad6\/?4$/i.test(fig) || /^[Ii]6\/?4$/.test(fig)) {
      const third = mode === "minor" ? 3 : 4;
      const pcs = [tonicPc, (tonicPc + third) % 12, (tonicPc + 7) % 12];
      return {
        raw: fig,
        pcs,
        rootPc: tonicPc,
        bassPc: (tonicPc + 7) % 12,
        quality: mode === "minor" ? "min" : "maj",
        func: "Dominant",
        isApplied: 0,
        isChromatic: 0,
        isSeventh: 0,
        isInversion: 1,
      };
    }

    if (fig.includes("Ger")) {
      const pcs = [8, 0, 3, 6].map((x) => (tonicPc + x) % 12);
      return { raw: fig, pcs, rootPc: (tonicPc + 8) % 12, bassPc: (tonicPc + 8) % 12, quality: "aug6", func: "Chromatic", isApplied: 0, isChromatic: 1, isSeventh: 1, isInversion: 1 };
    }
    if (fig.includes("Fr")) {
      const pcs = [8, 0, 2, 6].map((x) => (tonicPc + x) % 12);
      return { raw: fig, pcs, rootPc: (tonicPc + 8) % 12, bassPc: (tonicPc + 8) % 12, quality: "aug6", func: "Chromatic", isApplied: 0, isChromatic: 1, isSeventh: 1, isInversion: 1 };
    }
    if (fig.includes("It")) {
      const pcs = [8, 0, 6].map((x) => (tonicPc + x) % 12);
      return { raw: fig, pcs, rootPc: (tonicPc + 8) % 12, bassPc: (tonicPc + 8) % 12, quality: "aug6", func: "Chromatic", isApplied: 0, isChromatic: 1, isSeventh: 0, isInversion: 1 };
    }
    if (/^N6?$|^bII6?$/i.test(fig)) {
      const rootPc = (tonicPc + 1) % 12;
      const pcs = [rootPc, (rootPc + 4) % 12, (rootPc + 7) % 12];
      const bassPc = fig.includes("6") ? (rootPc + 4) % 12 : rootPc;
      return { raw: fig, pcs, rootPc, bassPc, quality: "maj", func: "Chromatic", isApplied: 0, isChromatic: 1, isSeventh: 0, isInversion: fig.includes("6") ? 1 : 0 };
    }

    // Applied chord X/Y
    if (fig.includes("/")) {
      const parts = fig.split("/");
      const target = parseSingleRN(parts[1], tonicPc, mode);
      const secTonic = target ? target.rootPc : (tonicPc + 7) % 12;
      const secMode = /^[a-z]/.test(parts[1].replace(/^[b#+-]+/, "")) ? "minor" : "major";
      const parsed = parseSingleRN(parts[0], secTonic, secMode);
      if (parsed) {
        parsed.raw = fig;
        parsed.func = "Applied";
        parsed.isApplied = 1;
        parsed.isChromatic = 1;
      }
      return parsed;
    }

    const m = fig.match(/^([b#+-]*)([IViv]+)(o|ø|\+|°)?(6\/5|65|4\/3|43|4\/2|42|6\/4|64|7|6|2)?/);
    if (!m) return null;
    const accStr = m[1] || "";
    const rnBody = m[2];
    const qualSym = (m[3] || "").replace("°", "o");
    const invFig = m[4] || "";

    const degIdx = ROMAN_DEG[rnBody.toLowerCase()];
    if (degIdx === undefined) return null;
    const scale = mode === "minor" ? SCALE_MINOR : SCALE_MAJOR;
    let shift = scale[degIdx];
    if (accStr.includes("b") || accStr.includes("-")) shift -= 1;
    if (accStr.includes("#")) shift += 1;
    // Harmonic minor leading tone for V / viio in minor if uppercase V or explicit o
    if (mode === "minor" && degIdx === 6 && (qualSym === "o" || rnBody === "vii") && !accStr) {
      shift = 11;
    }

    const rootPc = (tonicPc + shift + 12) % 12;
    const isUpper = rnBody === rnBody.toUpperCase();
    let third = isUpper ? 4 : 3;
    let fifth = 7;
    if (qualSym === "o" || qualSym === "ø") { third = 3; fifth = 6; }
    else if (qualSym === "+") { third = 4; fifth = 8; }

    const isSeventh = /(7|6\/5|65|4\/3|43|4\/2|42|2)/.test(invFig);
    const pcs = [rootPc, (rootPc + third) % 12, (rootPc + fifth) % 12];
    if (isSeventh) {
      let sev = 10;
      if (qualSym === "o" && invFig.includes("7")) sev = 9;
      else if (degIdx === 0 && isUpper && !qualSym) sev = 11;
      else if (degIdx === 3 && isUpper && mode === "major") sev = 11;
      pcs.push((rootPc + sev) % 12);
    }

    let bassIdx = 0;
    if (invFig === "6" || invFig === "6/5" || invFig === "65") bassIdx = 1;
    else if (invFig === "6/4" || invFig === "64" || invFig === "4/3" || invFig === "43") bassIdx = 2;
    else if (invFig === "4/2" || invFig === "42" || invFig === "2") bassIdx = Math.min(3, pcs.length - 1);

    const low = rnBody.toLowerCase();
    let func = "Tonic";
    if (low === "ii" || low === "iv") func = "Predominant";
    else if (low === "v" || low === "vii") func = "Dominant";
    else if (accStr) func = "Chromatic";

    return {
      raw: fig,
      pcs,
      rootPc,
      bassPc: pcs[bassIdx],
      quality: qualSym || (isUpper ? "maj" : "min"),
      func,
      isApplied: 0,
      isChromatic: accStr ? 1 : 0,
      isSeventh: isSeventh ? 1 : 0,
      isInversion: bassIdx > 0 ? 1 : 0,
    };
  }

  function parseChordTextSymbol(sym, tonicPc = 0, mode = "major") {
    const s = sym.trim();
    // Try chord symbol like C, Am, G7, Dm7, Fmaj7, Bdim, E7/G#
    const m = s.match(/^([A-G])([#b]?)(maj7|m7b5|m7|dim7|dim|aug|m|7)?(?:\/([A-G][#b]?))?$/);
    if (!m) return parseSingleRN(s, tonicPc, mode);
    const rootPc = noteStrToPc(m[1] + (m[2] || ""));
    if (rootPc === null) return null;
    const q = m[3] || "";
    let intervals = [0, 4, 7];
    if (q === "m") intervals = [0, 3, 7];
    else if (q === "dim") intervals = [0, 3, 6];
    else if (q === "aug") intervals = [0, 4, 8];
    else if (q === "7") intervals = [0, 4, 7, 10];
    else if (q === "maj7") intervals = [0, 4, 7, 11];
    else if (q === "m7") intervals = [0, 3, 7, 10];
    else if (q === "m7b5") intervals = [0, 3, 6, 10];
    else if (q === "dim7") intervals = [0, 3, 6, 9];
    const pcs = intervals.map((iv) => (rootPc + iv) % 12);
    const slashPc = m[4] ? noteStrToPc(m[4]) : null;
    const bassPc = slashPc !== null ? slashPc : rootPc;
    const rn = labelPitchSet(pcs, bassPc, tonicPc, mode);
    return { ...rn, raw: s };
  }

  function labelPitchSet(pcsInput, bassPc, tonicPc = 0, mode = "major") {
    const uniq = [...new Set(pcsInput.map((x) => ((x % 12) + 12) % 12))];
    if (!uniq.length) return { raw: "I", canon: "I", pcs: [0, 4, 7], rootPc: 0, bassPc: 0, func: "Tonic", isApplied: 0, isChromatic: 0, isSeventh: 0, isInversion: 0 };
    if (uniq.length === 1) {
      const r = uniq[0];
      return { raw: pcToName(r), canon: "I", pcs: uniq, rootPc: r, bassPc: r, func: "Tonic", isApplied: 0, isChromatic: 0, isSeventh: 0, isInversion: 0 };
    }

    const templates = [
      { name: "maj", ivs: [0, 4, 7], upper: true, sev: false, qual: "" },
      { name: "min", ivs: [0, 3, 7], upper: false, sev: false, qual: "" },
      { name: "dim", ivs: [0, 3, 6], upper: false, sev: false, qual: "o" },
      { name: "7", ivs: [0, 4, 7, 10], upper: true, sev: true, qual: "7" },
      { name: "maj7", ivs: [0, 4, 7, 11], upper: true, sev: true, qual: "7" },
      { name: "m7", ivs: [0, 3, 7, 10], upper: false, sev: true, qual: "7" },
      { name: "ø7", ivs: [0, 3, 6, 10], upper: false, sev: true, qual: "ø7" },
      { name: "o7", ivs: [0, 3, 6, 9], upper: false, sev: true, qual: "o7" },
    ];

    let best = { score: -99, root: uniq[0], tmpl: templates[0] };
    for (const root of uniq) {
      const rel = new Set(uniq.map((p) => (p - root + 12) % 12));
      for (const t of templates) {
        let hits = 0;
        for (const iv of t.ivs) if (rel.has(iv)) hits++;
        const extra = rel.size - hits;
        const bassBonus = root === bassPc ? 0.25 : 0;
        const sc = hits - extra * 0.6 - (t.ivs.length - hits) * 0.4 + bassBonus;
        if (sc > best.score) best = { score: sc, root, tmpl: t };
      }
    }

    const scale = mode === "minor" ? SCALE_MINOR : SCALE_MAJOR;
    const degInterval = (best.root - tonicPc + 12) % 12;
    const degMapMaj = { 0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII" };
    const degMapMin = { 0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV", 6: "#IV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "VII" };
    let sym = (mode === "minor" ? degMapMin : degMapMaj)[degInterval] || "I";
    if (!best.tmpl.upper) sym = sym.toLowerCase();
    const canon = `${sym}${best.tmpl.qual}`;
    const isInv = bassPc !== undefined && bassPc !== best.root ? 1 : 0;
    const diatonicSet = new Set(scale);
    const isChrom = (!diatonicSet.has(degInterval) || (degInterval === 2 && best.tmpl.upper && best.tmpl.sev)) ? 1 : 0;
    const isApp = (degInterval === 2 && best.tmpl.upper) || (degInterval === 9 && best.tmpl.upper) ? 1 : 0;

    let func = "Tonic";
    if (degInterval === 5 || degInterval === 2) func = "Predominant";
    else if (degInterval === 7 || degInterval === 11) func = "Dominant";
    else if (isApp) func = "Applied";
    else if (isChrom) func = "Chromatic";

    const displayName = `${pcToName(best.root)}${best.tmpl.name === "maj" ? "" : best.tmpl.name === "min" ? "m" : best.tmpl.name}`;
    return {
      raw: displayName,
      canon,
      pcs: uniq,
      rootPc: best.root,
      bassPc: bassPc !== undefined ? bassPc : best.root,
      func,
      isApplied: isApp,
      isChromatic: isChrom,
      isSeventh: best.tmpl.sev ? 1 : 0,
      isInversion: isInv,
    };
  }

  function generateSATBCandidates(chordInfo, maxCandidates = 28) {
    const pcs = chordInfo.pcs && chordInfo.pcs.length ? chordInfo.pcs : [0, 4, 7];
    const bassPc = chordInfo.bassPc !== undefined ? chordInfo.bassPc : pcs[0];
    const rootPc = chordInfo.rootPc !== undefined ? chordInfo.rootPc : pcs[0];

    // Candidate bass pitches in [40..60]
    const bassOpts = [];
    for (let m = 40; m <= 60; m++) if (m % 12 === bassPc) bassOpts.push(m);
    if (!bassOpts.length) bassOpts.push(48 + bassPc);

    // Upper voice pitches
    const tenorOpts = [], altoOpts = [], sopOpts = [];
    for (let m = 48; m <= 68; m++) if (pcs.includes(m % 12)) tenorOpts.push(m);
    for (let m = 55; m <= 75; m++) if (pcs.includes(m % 12)) altoOpts.push(m);
    for (let m = 60; m <= 81; m++) if (pcs.includes(m % 12)) sopOpts.push(m);

    const required = pcs.slice(0, 3);
    const out = [];
    for (const b of bassOpts) {
      for (const t of tenorOpts) {
        if (t <= b || t - b > 16) continue;
        for (const a of altoOpts) {
          if (a <= t || a - t > 12) continue;
          for (const s of sopOpts) {
            if (s <= a || s - a > 12) continue;
            const present = new Set([b % 12, t % 12, a % 12, s % 12]);
            let missing = 0;
            for (const req of required) if (!present.has(req)) missing++;
            if (missing > 0) continue;
            // Gentle preference for balanced register & doubling root
            const rootDouble = [b % 12, t % 12, a % 12, s % 12].filter((x) => x === rootPc).length >= 2 ? 0 : 1.5;
            const centerPenalty = Math.abs(s - 71) * 0.15 + Math.abs(b - 48) * 0.12 + rootDouble;
            out.push({ midis: [b, t, a, s], baseCost: centerPenalty });
          }
        }
      }
    }
    out.sort((x, y) => x.baseCost - y.baseCost);
    return out.slice(0, maxCandidates);
  }

  function transitionCost(vPrev, vCurr, strictCounterpoint, tonicPc) {
    let cost = 0;
    for (let i = 0; i < 4; i++) {
      const d = Math.abs(vCurr[i] - vPrev[i]);
      cost += d * (i === 0 ? 0.6 : 1.0); // Bass allowed slightly larger root leaps
      if (d > 5 && i > 0) cost += (d - 5) * 2.5;
    }

    if (strictCounterpoint) {
      for (let i = 0; i < 4; i++) {
        for (let j = i + 1; j < 4; j++) {
          const d1 = vCurr[i] - vPrev[i];
          const d2 = vCurr[j] - vPrev[j];
          if (d1 === 0 && d2 === 0) continue;
          // Contrary bonus
          if ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) cost -= 0.7;
          if (d1 !== 0 && d2 !== 0 && Math.sign(d1) === Math.sign(d2)) {
            const iv1 = Math.abs(vPrev[j] - vPrev[i]) % 12;
            const iv2 = Math.abs(vCurr[j] - vCurr[i]) % 12;
            if (iv1 === 7 && iv2 === 7) cost += 600; // Parallel 5ths!
            if (iv1 === 0 && iv2 === 0) cost += 600; // Parallel 8ves!
            // Hidden 5th/8ve in outer voices when soprano leaps
            if (i === 0 && j === 3 && Math.abs(d2) > 2 && (iv2 === 0 || iv2 === 7)) {
              cost += 40;
            }
          }
        }
      }
      // Encourage leading-tone resolution to tonic in soprano/alto
      const lt = (tonicPc + 11) % 12;
      for (let i = 1; i < 4; i++) {
        if (vPrev[i] % 12 === lt && vCurr[i] % 12 !== tonicPc && vCurr[i] !== vPrev[i]) {
          cost += 8;
        }
      }
    }
    return cost;
  }

  function voiceLeadSATB(chordSeq, tonicPc = 0, mode = "major", strictCounterpoint = true) {
    if (!chordSeq.length) return [];
    const parsed = chordSeq.map((ch) =>
      typeof ch === "string" ? (parseSingleRN(ch, tonicPc, mode) || parseSingleRN("I", tonicPc, mode)) : ch
    );
    const layers = parsed.map((p) => {
      const cands = generateSATBCandidates(p, 26);
      if (cands.length) return cands;
      const pcs = p.pcs && p.pcs.length >= 3 ? p.pcs : [tonicPc, (tonicPc + 4) % 12, (tonicPc + 7) % 12];
      return [{ midis: [48 + pcs[0], 55 + pcs[1], 60 + pcs[2], 72 + pcs[0]], baseCost: 0 }];
    });

    const dp = [layers[0].map((c) => c.baseCost)];
    const back = [];
    for (let t = 1; t < layers.length; t++) {
      const prevLayer = layers[t - 1];
      const currLayer = layers[t];
      const row = new Array(currLayer.length).fill(Infinity);
      const bRow = new Array(currLayer.length).fill(0);
      for (let j = 0; j < currLayer.length; j++) {
        for (let i = 0; i < prevLayer.length; i++) {
          const c = dp[t - 1][i] + currLayer[j].baseCost + transitionCost(prevLayer[i].midis, currLayer[j].midis, strictCounterpoint, tonicPc);
          if (c < row[j]) {
            row[j] = c;
            bRow[j] = i;
          }
        }
      }
      dp.push(row);
      back.push(bRow);
    }

    let bestIdx = 0;
    const lastRow = dp[dp.length - 1];
    for (let i = 1; i < lastRow.length; i++) if (lastRow[i] < lastRow[bestIdx]) bestIdx = i;

    const chosen = new Array(layers.length);
    chosen[layers.length - 1] = layers[layers.length - 1][bestIdx].midis;
    let cur = bestIdx;
    for (let t = layers.length - 2; t >= 0; t--) {
      cur = back[t][cur];
      chosen[t] = layers[t][cur].midis;
    }

    return parsed.map((p, idx) => ({
      rn: p.raw,
      func: p.func,
      midis: chosen[idx],
      pcs: p.pcs,
    }));
  }

  function auditVoiceLeading(slices, tonicPc = 0, mode = "major") {
    const violations = [];
    let contrary = 0, oblique = 0, similar = 0, parallel = 0, totalPairs = 0;
    let p5Count = 0, p8Count = 0, movingPairs = 0;
    let crossingCount = 0, dissonantSlices = 0;
    const l1List = [];
    const pcCounts = new Array(12).fill(0);
    const relPcCounts = new Array(12).fill(0);

    const romanLabels = [];
    let modulations = 0;
    let prevKey = null;

    for (let t = 0; t < slices.length; t++) {
      const mList = [...(slices[t].midis || [])].filter((x) => x > 0);
      if (!mList.length) continue;
      const dur = slices[t].dur || 1;
      const pcs = [...new Set(mList.map((m) => m % 12))];
      for (const m of mList) {
        const pc = m % 12;
        pcCounts[pc] += dur;
        relPcCounts[(pc - tonicPc + 12) % 12] += dur;
      }

      // Vertical dissonance check (m2/M2/m7/M7/tritone)
      let hasDiss = false;
      for (let i = 0; i < pcs.length && !hasDiss; i++) {
        for (let j = i + 1; j < pcs.length; j++) {
          const ic = Math.min((pcs[j] - pcs[i] + 12) % 12, (pcs[i] - pcs[j] + 12) % 12);
          if (ic === 1 || ic === 2 || ic === 6) { hasDiss = true; break; }
        }
      }
      if (hasDiss) dissonantSlices++;

      // Spacing & crossing check for 4-voice slices
      if (mList.length === 4) {
        if (mList[0] > mList[1] || mList[1] > mList[2] || mList[2] > mList[3]) {
          crossingCount++;
          violations.push({ index: t, measure: slices[t].measure || t + 1, type: "Voice Crossing", detail: `Voices out of B<T<A<S order (${mList.map(midiToName).join(", ")})` });
        }
        if (mList[2] - mList[1] > 12 || mList[3] - mList[2] > 12) {
          violations.push({ index: t, measure: slices[t].measure || t + 1, type: "Spacing > Octave", detail: `Upper voices exceed octave gap (${mList.map(midiToName).join(", ")})` });
        }
      }

      const rnObj = slices[t].rnObj || labelPitchSet(pcs, Math.min(...mList) % 12, tonicPc, mode);
      romanLabels.push(rnObj);

      if (t === 0) continue;
      const prevM = [...(slices[t - 1].midis || [])];
      const nV = Math.min(prevM.length, mList.length);
      if (nV < 2) continue;

      let stepSum = 0;
      for (let v = 0; v < nV; v++) {
        const d = Math.abs(mList[v] - prevM[v]);
        stepSum += d;
        if (v > 0 && d > 7) {
          violations.push({ index: t, measure: slices[t].measure || t + 1, type: "Large Melodic Leap", detail: `Voice ${v + 1} leaps ${d} semitones (${midiToName(prevM[v])} → ${midiToName(mList[v])})` });
        }
      }
      l1List.push(stepSum / nV);

      const voiceNames = nV === 4 ? ["Bass", "Tenor", "Alto", "Soprano"] : Array.from({ length: nV }, (_, k) => `V${k + 1}`);
      for (let i = 0; i < nV; i++) {
        for (let j = i + 1; j < nV; j++) {
          const d1 = mList[i] - prevM[i];
          const d2 = mList[j] - prevM[j];
          if (d1 === 0 && d2 === 0) continue;
          totalPairs++;
          if (d1 === 0 || d2 === 0) oblique++;
          else if ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) contrary++;
          else {
            movingPairs++;
            const iv1 = Math.abs(prevM[j] - prevM[i]);
            const iv2 = Math.abs(mList[j] - mList[i]);
            if (iv1 === iv2) parallel++;
            else similar++;
            if (iv1 % 12 === 7 && iv2 % 12 === 7 && iv1 > 0 && iv2 > 0) {
              p5Count++;
              violations.push({ index: t, measure: slices[t].measure || t + 1, type: "Parallel Fifths", detail: `${voiceNames[i]} & ${voiceNames[j]}: ${midiToName(prevM[i])}-${midiToName(prevM[j])} → ${midiToName(mList[i])}-${midiToName(mList[j])}` });
            } else if (iv1 % 12 === 0 && iv2 % 12 === 0) {
              p8Count++;
              violations.push({ index: t, measure: slices[t].measure || t + 1, type: "Parallel Octaves", detail: `${voiceNames[i]} & ${voiceNames[j]}: ${midiToName(prevM[i])}-${midiToName(prevM[j])} → ${midiToName(mList[i])}-${midiToName(mList[j])}` });
            }
          }
        }
      }
    }

    // Build harmonic feature vector aligned with Python classifier
    const nR = Math.max(1, romanLabels.length);
    const canonCounts = {};
    const bigramCounts = {};
    let fifthsMoves = 0, stepMoves = 0, mediantMoves = 0, retro = 0;
    for (let i = 0; i < romanLabels.length; i++) {
      const c = romanLabels[i].canon || romanLabels[i].raw;
      canonCounts[c] = (canonCounts[c] || 0) + 1;
      if (i > 0) {
        const pc = romanLabels[i - 1].canon || romanLabels[i - 1].raw;
        const key = `${pc}|${c}`;
        bigramCounts[key] = (bigramCounts[key] || 0) + 1;
        const diff = (romanLabels[i].rootPc - romanLabels[i - 1].rootPc + 12) % 12;
        if (diff === 5 || diff === 7) fifthsMoves++;
        else if (diff === 1 || diff === 2 || diff === 10 || diff === 11) stepMoves++;
        else if (diff === 3 || diff === 4 || diff === 8 || diff === 9) mediantMoves++;
        if (romanLabels[i - 1].func === "Dominant" && romanLabels[i].func === "Predominant") retro++;
      }
    }
    const chordEnt = shannonEntropy(Object.values(canonCounts));
    let bigramEnt = 0;
    if (nR > 1) {
      const totB = nR - 1;
      for (const [k, cnt] of Object.entries(bigramCounts)) {
        const p1 = k.split("|")[0];
        bigramEnt -= (cnt / totB) * Math.log2(cnt / canonCounts[p1]);
      }
    }
    const relSum = relPcCounts.reduce((a, b) => a + b, 0) || 1;
    const relNorm = relPcCounts.map((v) => v / relSum);
    const pcEnt = shannonEntropy(relNorm);
    const ksEst = estimateKeyKS(pcCounts);

    const nTrans = Math.max(1, romanLabels.length - 1);
    const features = {
      chord_entropy_bits: chordEnt,
      bigram_entropy_rate: bigramEnt,
      pc_entropy_bits: pcEnt,
      ks_key_clarity: ksEst.r,
      modulation_per_100: (100 * modulations) / nR,
      applied_rate: romanLabels.filter((r) => r.isApplied).length / nR,
      chromatic_rate: romanLabels.filter((r) => r.isChromatic).length / nR,
      seventh_rate: romanLabels.filter((r) => r.isSeventh).length / nR,
      inversion_rate: romanLabels.filter((r) => r.isInversion).length / nR,
      aug6_rate: romanLabels.filter((r) => String(r.raw).includes("+6")).length / nR,
      tonic_share: romanLabels.filter((r) => r.func === "Tonic").length / nR,
      predom_share: romanLabels.filter((r) => r.func === "Predominant").length / nR,
      dom_share: romanLabels.filter((r) => r.func === "Dominant").length / nR,
      fifths_motion_rate: fifthsMoves / nTrans,
      step_motion_rate: stepMoves / nTrans,
      mediant_motion_rate: mediantMoves / nTrans,
      retrogression_per_100: (100 * retro) / nTrans,
      minor_share: mode === "minor" ? 1 : 0,
    };
    for (let i = 0; i < 12; i++) features[`rel_pc_${i}`] = relNorm[i];

    return {
      nSlices: slices.length,
      totalPairs,
      contraryRate: totalPairs ? contrary / totalPairs : 0,
      obliqueRate: totalPairs ? oblique / totalPairs : 0,
      similarRate: totalPairs ? similar / totalPairs : 0,
      parallelRate: totalPairs ? parallel / totalPairs : 0,
      parallelFifthsPer100: movingPairs ? (100 * p5Count) / movingPairs : 0,
      parallelOctavesPer100: movingPairs ? (100 * p8Count) / movingPairs : 0,
      p5Count,
      p8Count,
      crossingCount,
      meanVL: l1List.length ? l1List.reduce((a, b) => a + b, 0) / l1List.length : 0,
      dissonanceRate: slices.length ? dissonantSlices / slices.length : 0,
      estimatedKey: ksEst,
      relPcProfile: relNorm,
      romanLabels,
      violations,
      features,
    };
  }

  function predictLinearClassifier(featureMap, linearModel) {
    const x = linearModel.features.map((f, idx) => {
      const val = featureMap[f] !== undefined ? featureMap[f] : 0;
      const sc = linearModel.scaler_scale[idx] || 1;
      return (val - linearModel.scaler_mean[idx]) / sc;
    });
    const logits = linearModel.classes.map((_, cIdx) => {
      let sum = linearModel.intercept[cIdx];
      const w = linearModel.coef[cIdx];
      for (let j = 0; j < x.length; j++) sum += w[j] * x[j];
      return sum;
    });
    const maxL = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - maxL));
    const zSum = exps.reduce((a, b) => a + b, 0) || 1;
    return linearModel.classes
      .map((cls, i) => ({ label: cls, prob: exps[i] / zSum }))
      .sort((a, b) => b.prob - a.prob);
  }

  window.CantusTheory = {
    PC_NAMES,
    midiToName,
    pcToName,
    noteStrToPc,
    estimateKeyKS,
    parseSingleRN,
    parseChordTextSymbol,
    labelPitchSet,
    voiceLeadSATB,
    auditVoiceLeading,
    predictLinearClassifier,
  };
})();
