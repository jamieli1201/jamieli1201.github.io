/* Browser MusicXML (.xml/.musicxml/.mxl via JSZip) & Standard MIDI File (.mid) Parser + Exporter */
(function () {
  function parseMusicXMLString(xmlText) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(xmlText, "application/xml");
    const err = doc.querySelector("parsererror");
    if (err) throw new Error("Invalid MusicXML document.");

    const parts = [...doc.querySelectorAll("part")];
    if (!parts.length) throw new Error("No <part> elements found in MusicXML.");

    const eventsByOffset = new Map();
    const stepMap = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

    parts.slice(0, 6).forEach((part, pIdx) => {
      let divisions = 1;
      let cursor = 0;
      let lastNonChordStart = 0;
      const measures = [...part.querySelectorAll("measure")];
      measures.forEach((meas, mIdx) => {
        const measNum = parseInt(meas.getAttribute("number") || String(mIdx + 1), 10);
        const divNode = meas.querySelector("attributes > divisions");
        if (divNode) divisions = Math.max(1, parseInt(divNode.textContent, 10) || divisions);

        for (const child of meas.children) {
          if (child.tagName === "backup") {
            const d = parseFloat(child.querySelector("duration")?.textContent || "0") / divisions;
            cursor = Math.max(0, cursor - d);
          } else if (child.tagName === "forward") {
            const d = parseFloat(child.querySelector("duration")?.textContent || "0") / divisions;
            cursor += d;
          } else if (child.tagName === "note") {
            const isChord = !!child.querySelector("chord");
            const durQ = parseFloat(child.querySelector("duration")?.textContent || "0") / divisions;
            const start = isChord ? lastNonChordStart : cursor;
            if (!isChord) {
              lastNonChordStart = cursor;
              cursor += durQ;
            }
            if (child.querySelector("rest")) continue;
            const pitchEl = child.querySelector("pitch");
            if (!pitchEl) continue;
            const step = pitchEl.querySelector("step")?.textContent?.trim();
            const alter = parseInt(pitchEl.querySelector("alter")?.textContent || "0", 10);
            const octave = parseInt(pitchEl.querySelector("octave")?.textContent || "4", 10);
            if (!step || stepMap[step] === undefined) continue;
            const midi = (octave + 1) * 12 + stepMap[step] + alter;
            const key = Math.round(start * 8) / 8;
            if (!eventsByOffset.has(key)) eventsByOffset.set(key, { offset: key, measure: measNum, dur: Math.max(0.25, durQ || 1), midis: [] });
            eventsByOffset.get(key).midis.push(midi);
          }
        }
      });
    });

    const slices = [...eventsByOffset.values()]
      .sort((a, b) => a.offset - b.offset)
      .map((s) => ({ ...s, midis: [...new Set(s.midis)].sort((a, b) => a - b) }))
      .filter((s) => s.midis.length > 0);
    if (!slices.length) throw new Error("No pitched notes found in MusicXML.");
    return slices.slice(0, 220);
  }

  async function parseMXLBuffer(arrayBuf) {
    if (!window.JSZip) throw new Error("JSZip library is not loaded.");
    const zip = await window.JSZip.loadAsync(arrayBuf);
    let targetFile = null;
    if (zip.file("META-INF/container.xml")) {
      const cXml = await zip.file("META-INF/container.xml").async("string");
      const m = cXml.match(/full-path="([^"]+)"/);
      if (m && zip.file(m[1])) targetFile = zip.file(m[1]);
    }
    if (!targetFile) {
      const xmlNames = Object.keys(zip.files).filter((n) => !n.startsWith("META-INF") && /\.(xml|musicxml)$/i.test(n));
      if (xmlNames.length) targetFile = zip.file(xmlNames[0]);
    }
    if (!targetFile) throw new Error("No MusicXML entry found inside .mxl archive.");
    const text = await targetFile.async("string");
    return parseMusicXMLString(text);
  }

  function parseMIDIBuffer(arrayBuf) {
    const view = new DataView(arrayBuf);
    let pos = 0;
    function readStr(n) {
      let s = "";
      for (let i = 0; i < n; i++) s += String.fromCharCode(view.getUint8(pos++));
      return s;
    }
    function readU32() { const v = view.getUint32(pos); pos += 4; return v; }
    function readU16() { const v = view.getUint16(pos); pos += 2; return v; }
    function readVLQ() {
      let val = 0;
      while (pos < view.byteLength) {
        const b = view.getUint8(pos++);
        val = (val << 7) | (b & 0x7f);
        if ((b & 0x80) === 0) break;
      }
      return val;
    }

    if (readStr(4) !== "MThd") throw new Error("Not a valid Standard MIDI file (missing MThd).");
    const hdrLen = readU32();
    pos += 2; // format
    const nTracks = readU16();
    const division = readU16();
    pos += Math.max(0, hdrLen - 6);

    const eventsByBeat = new Map();
    for (let tr = 0; tr < nTracks && pos < view.byteLength; tr++) {
      const tag = readStr(4);
      const trLen = readU32();
      const trEnd = pos + trLen;
      if (tag !== "MTrk") { pos = trEnd; continue; }

      let ticks = 0;
      let runningStatus = 0;
      while (pos < trEnd) {
        ticks += readVLQ();
        let status = view.getUint8(pos);
        if (status < 0x80) {
          status = runningStatus;
        } else {
          pos++;
          if (status < 0xf0) runningStatus = status;
        }
        const type = status & 0xf0;
        const ch = status & 0x0f;
        if (type === 0x90 || type === 0x80) {
          const note = view.getUint8(pos++);
          const vel = view.getUint8(pos++);
          if (type === 0x90 && vel > 0 && ch !== 9) {
            const q = Math.round((ticks / Math.max(1, division)) * 4) / 4;
            if (!eventsByBeat.has(q)) eventsByBeat.set(q, { offset: q, measure: Math.floor(q / 4) + 1, dur: 1.0, midis: [] });
            eventsByBeat.get(q).midis.push(note);
          }
        } else if (type === 0xa0 || type === 0xb0 || type === 0xe0) {
          pos += 2;
        } else if (type === 0xc0 || type === 0xd0) {
          pos += 1;
        } else if (status === 0xff) {
          pos++; // meta type
          const mLen = readVLQ();
          pos += mLen;
        } else if (status === 0xf0 || status === 0xf7) {
          const sLen = readVLQ();
          pos += sLen;
        } else {
          break;
        }
      }
      pos = trEnd;
    }

    const slices = [...eventsByBeat.values()]
      .sort((a, b) => a.offset - b.offset)
      .map((s) => ({ ...s, midis: [...new Set(s.midis)].sort((a, b) => a - b) }))
      .filter((s) => s.midis.length > 0);
    if (!slices.length) throw new Error("No pitched note-on events found in MIDI file.");
    return slices.slice(0, 220);
  }

  function exportMIDIBlob(steps, bpm = 92) {
    const ppq = 480;
    const usPerBeat = Math.round(60000000 / Math.max(40, bpm));
    const bytes = [];
    function pushU32(n) { bytes.push((n >> 24) & 255, (n >> 16) & 255, (n >> 8) & 255, n & 255); }
    function pushU16(n) { bytes.push((n >> 8) & 255, n & 255); }
    function vlq(n) {
      const buf = [n & 0x7f];
      let v = n >> 7;
      while (v > 0) { buf.unshift((v & 0x7f) | 0x80); v >>= 7; }
      return buf;
    }

    const trk = [
      0x00, 0xff, 0x51, 0x03, (usPerBeat >> 16) & 255, (usPerBeat >> 8) & 255, usPerBeat & 255,
      0x00, 0xc0, 0x00,
    ];
    steps.forEach((st) => {
      const durTicks = Math.max(120, Math.round((st.dur || 2) * ppq));
      const midis = st.midis || [];
      midis.forEach((m, idx) => {
        trk.push(...vlq(idx === 0 ? 0 : 0), 0x90, m & 127, 78);
      });
      midis.forEach((m, idx) => {
        trk.push(...vlq(idx === 0 ? durTicks : 0), 0x80, m & 127, 0);
      });
    });
    trk.push(0x00, 0xff, 0x2f, 0x00);

    // MThd header
    bytes.push(0x4d, 0x54, 0x68, 0x64);
    pushU32(6);
    pushU16(0);
    pushU16(1);
    pushU16(ppq);
    // MTrk
    bytes.push(0x4d, 0x54, 0x72, 0x6b);
    pushU32(trk.length);
    bytes.push(...trk);
    return new Blob([new Uint8Array(bytes)], { type: "audio/midi" });
  }

  function exportMusicXMLString(steps, title = "Cantus & Lattice Progression", keyLabel = "C major") {
    const pitchNames = [
      ["C", 0], ["C", 1], ["D", 0], ["E", -1], ["E", 0], ["F", 0],
      ["F", 1], ["G", 0], ["A", -1], ["A", 0], ["B", -1], ["B", 0],
    ];
    let measXml = "";
    for (let i = 0; i < steps.length; i += 2) {
      const measNum = Math.floor(i / 2) + 1;
      const attr = measNum === 1
        ? `<attributes><divisions>2</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>`
        : "";
      let notesXml = "";
      for (let b = 0; b < 2 && i + b < steps.length; b++) {
        const st = steps[i + b];
        const midis = st.midis || [];
        midis.forEach((m, nIdx) => {
          const pc = ((m % 12) + 12) % 12;
          const oct = Math.floor(m / 12) - 1;
          const [step, alter] = pitchNames[pc];
          const chordTag = nIdx > 0 ? "<chord/>" : "";
          const alterTag = alter !== 0 ? `<alter>${alter}</alter>` : "";
          const lyricTag = nIdx === 0 && st.rn ? `<lyric><text>${st.rn}</text></lyric>` : "";
          notesXml += `<note>${chordTag}<pitch><step>${step}</step>${alterTag}<octave>${oct}</octave></pitch><duration>4</duration><type>half</type>${lyricTag}</note>`;
        });
      }
      measXml += `<measure number="${measNum}">${attr}${notesXml}</measure>`;
    }
    return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>${title} (${keyLabel})</work-title></work>
  <part-list><score-part id="P1"><part-name>Harmony</part-name></score-part></part-list>
  <part id="P1">${measXml}</part>
</score-partwise>`;
  }

  window.CantusIO = {
    parseMusicXMLString,
    parseMXLBuffer,
    parseMIDIBuffer,
    exportMIDIBlob,
    exportMusicXMLString,
  };
})();
