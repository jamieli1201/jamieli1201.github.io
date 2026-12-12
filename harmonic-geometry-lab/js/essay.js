/* Essay page: Dynamic Era Tables + Interactive D3 Scatter Explorer & Zipf Curve */
(function () {
  function buildEraTables(results) {
    const wirBody = document.getElementById("essay-wir-tbody");
    if (wirBody && results.theory?.wir_era_summary) {
      wirBody.innerHTML = results.theory.wir_era_summary
        .map(
          (r) => `<tr>
            <td><strong>${r.era}</strong></td>
            <td class="num">${r.n_works.toLocaleString()}</td>
            <td class="num">${r.chord_entropy_bits.mean.toFixed(2)}</td>
            <td class="num">${r.bigram_entropy_rate.mean.toFixed(2)}</td>
            <td class="num">${(r.chromatic_rate.mean * 100).toFixed(1)}%</td>
            <td class="num">${(r.seventh_rate.mean * 100).toFixed(1)}%</td>
            <td class="num">${r.modulation_per_100.mean.toFixed(2)}</td>
            <td class="num">${r.retrogression_per_100.mean.toFixed(2)}</td>
          </tr>`
        )
        .join("");
    }

    const vlBody = document.getElementById("essay-vl-tbody");
    if (vlBody && results.theory?.vl_era_summary) {
      vlBody.innerHTML = results.theory.vl_era_summary
        .map(
          (r) => `<tr>
            <td><strong>${r.era}</strong></td>
            <td class="num">${r.n_works.toLocaleString()}</td>
            <td class="num">${r.n_voices.mean.toFixed(1)}</td>
            <td class="num">${(r.contrary_rate.mean * 100).toFixed(1)}%</td>
            <td class="num">${r.parallel_fifths_per_100.mean.toFixed(2)}</td>
            <td class="num">${r.parallel_octaves_per_100.mean.toFixed(2)}</td>
            <td class="num">${r.mean_vl_l1_semitones.mean.toFixed(2)}</td>
            <td class="num">${(r.dissonance_slice_rate.mean * 100).toFixed(1)}%</td>
          </tr>`
        )
        .join("");
    }

    const vl4Body = document.getElementById("essay-vl4-tbody");
    if (vl4Body && results.theory?.vl_4plus_summary) {
      vl4Body.innerHTML = results.theory.vl_4plus_summary
        .map(
          (r) => `<tr>
            <td><strong>${r.era}</strong></td>
            <td class="num">${r.n_works.toLocaleString()}</td>
            <td class="num">${(r.contrary_rate.mean * 100).toFixed(1)}%</td>
            <td class="num">${r.parallel_fifths_per_100.mean.toFixed(2)}</td>
            <td class="num">${r.parallel_octaves_per_100.mean.toFixed(2)}</td>
            <td class="num">${r.mean_vl_l1_semitones.mean.toFixed(2)}</td>
            <td class="num">${(r.dissonance_slice_rate.mean * 100).toFixed(1)}%</td>
          </tr>`
        )
        .join("");
    }
  }

  function renderScatter(scatterData) {
    const container = document.getElementById("essay-scatter-viz");
    const datasetSel = document.getElementById("scatter-dataset");
    const xSel = document.getElementById("scatter-x");
    const ySel = document.getElementById("scatter-y");
    const eraSel = document.getElementById("scatter-era");
    const tooltip = document.getElementById("scatter-tooltip");
    if (!container || !window.d3) return;

    const AXES = {
      harmony: [
        { key: "chrom", label: "Chromaticism Rate" },
        { key: "sev", label: "Seventh-Chord Rate" },
        { key: "H1", label: "Unigram Chord Entropy (bits)" },
        { key: "H2", label: "Bigram Entropy Rate (bits)" },
        { key: "mod", label: "Modulations / 100 Chords" },
        { key: "fifths", label: "Fifths Root Motion Rate" },
        { key: "med", label: "Mediant Root Motion Rate" },
      ],
      vl: [
        { key: "contrary", label: "Contrary Motion Rate" },
        { key: "diss", label: "Dissonance Slice Rate" },
        { key: "l1", label: "Voice-Leading L1 (semitones)" },
        { key: "p5", label: "Parallel 5ths / 100 pairs" },
        { key: "p8", label: "Parallel 8ves / 100 pairs" },
        { key: "pcH", label: "Pitch-Class Entropy (bits)" },
      ],
    };

    function populateAxisSelects() {
      const mode = datasetSel.value;
      const opts = AXES[mode];
      xSel.innerHTML = opts.map((o) => `<option value="${o.key}">${o.label}</option>`).join("");
      ySel.innerHTML = opts.map((o) => `<option value="${o.key}">${o.label}</option>`).join("");
      xSel.selectedIndex = 0;
      ySel.selectedIndex = mode === "harmony" ? 3 : 1;
    }

    function draw() {
      const mode = datasetSel.value;
      const rawRows = mode === "harmony" ? scatterData.harmony_works : scatterData.voice_leading_scores;
      const eraFilter = eraSel.value;
      const rows = eraFilter === "ALL" ? rawRows : rawRows.filter((r) => r.era === eraFilter);
      const xKey = xSel.value;
      const yKey = ySel.value;
      const xLabel = AXES[mode].find((a) => a.key === xKey)?.label || xKey;
      const yLabel = AXES[mode].find((a) => a.key === yKey)?.label || yKey;

      container.innerHTML = "";
      const width = 720;
      const height = 400;
      const margin = { top: 20, right: 24, bottom: 48, left: 58 };

      const svg = d3
        .select(container)
        .append("svg")
        .attr("viewBox", `0 0 ${width} ${height}`)
        .attr("role", "img")
        .attr("aria-label", `Scatter plot of ${yLabel} versus ${xLabel}`);

      const xExt = d3.extent(rows, (d) => d[xKey]);
      const yExt = d3.extent(rows, (d) => d[yKey]);
      const xPad = (xExt[1] - xExt[0]) * 0.05 || 0.1;
      const yPad = (yExt[1] - yExt[0]) * 0.05 || 0.1;

      const xScale = d3.scaleLinear().domain([xExt[0] - xPad, xExt[1] + xPad]).range([margin.left, width - margin.right]);
      const yScale = d3.scaleLinear().domain([yExt[0] - yPad, yExt[1] + yPad]).range([height - margin.bottom, margin.top]);

      const axisColor = getComputedStyle(document.documentElement).getPropertyValue("--color-ink-muted").trim() || "#525a69";

      svg
        .append("g")
        .attr("transform", `translate(0,${height - margin.bottom})`)
        .call(d3.axisBottom(xScale).ticks(7))
        .attr("color", axisColor);

      svg
        .append("g")
        .attr("transform", `translate(${margin.left},0)`)
        .call(d3.axisLeft(yScale).ticks(6))
        .attr("color", axisColor);

      svg
        .append("text")
        .attr("x", (margin.left + width - margin.right) / 2)
        .attr("y", height - 10)
        .attr("text-anchor", "middle")
        .attr("fill", axisColor)
        .style("font-size", "12px")
        .text(xLabel);

      svg
        .append("text")
        .attr("transform", "rotate(-90)")
        .attr("x", -(margin.top + height - margin.bottom) / 2)
        .attr("y", 16)
        .attr("text-anchor", "middle")
        .attr("fill", axisColor)
        .style("font-size", "12px")
        .text(yLabel);

      svg
        .append("g")
        .selectAll("circle")
        .data(rows)
        .join("circle")
        .attr("cx", (d) => xScale(d[xKey]))
        .attr("cy", (d) => yScale(d[yKey]))
        .attr("r", 3.4)
        .attr("fill", (d) => window.CantusLab.ERA_COLORS[d.era] || "#888")
        .attr("fill-opacity", 0.58)
        .on("mouseenter", (_, d) => {
          if (tooltip) {
            const cleanId = d.id.split("::").slice(-2).join(" · ").replace(/_/g, " ");
            tooltip.textContent = `${d.composer} (${d.era}) — ${cleanId} | ${xLabel}: ${d[xKey]} | ${yLabel}: ${d[yKey]}`;
          }
        });
    }

    populateAxisSelects();
    draw();
    datasetSel.addEventListener("change", () => { populateAxisSelects(); draw(); });
    xSel.addEventListener("change", draw);
    ySel.addEventListener("change", draw);
    eraSel.addEventListener("change", draw);
    window.addEventListener("themechange", draw);
  }

  function renderZipf(netData) {
    const container = document.getElementById("essay-zipf-viz");
    if (!container || !window.d3 || !netData.zipf_curves) return;

    function draw() {
      container.innerHTML = "";
      const width = 720;
      const height = 320;
      const margin = { top: 20, right: 24, bottom: 44, left: 56 };
      const svg = d3.select(container).append("svg").attr("viewBox", `0 0 ${width} ${height}`);

      const eras = ["Medieval/Renaissance", "Baroque", "Classical", "Romantic", "Early Modern"].filter((e) => netData.zipf_curves[e]);
      const xScale = d3.scaleLog().domain([1, 35]).range([margin.left, width - margin.right]);
      const yScale = d3.scaleLog().domain([0.002, 0.35]).range([height - margin.bottom, margin.top]);
      const axisColor = getComputedStyle(document.documentElement).getPropertyValue("--color-ink-muted").trim() || "#525a69";

      svg.append("g").attr("transform", `translate(0,${height - margin.bottom})`).call(d3.axisBottom(xScale).ticks(5, "~g")).attr("color", axisColor);
      svg.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(yScale).ticks(5, ".0%")).attr("color", axisColor);

      svg.append("text").attr("x", width / 2).attr("y", height - 8).attr("text-anchor", "middle").attr("fill", axisColor).style("font-size", "12px").text("Harmonic Chord Frequency Rank (log scale)");
      svg.append("text").attr("transform", "rotate(-90)").attr("x", -height / 2).attr("y", 15).attr("text-anchor", "middle").attr("fill", axisColor).style("font-size", "12px").text("Relative Share (log scale)");

      const line = d3.line().x((d) => xScale(d.rank)).y((d) => yScale(Math.max(0.002, d.prob)));

      eras.forEach((era, idx) => {
        const pts = netData.zipf_curves[era].filter((d) => d.rank <= 35);
        const col = window.CantusLab.ERA_COLORS[era];
        svg.append("path").datum(pts).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2.2).attr("d", line);
        svg.append("circle").attr("cx", width - 170).attr("cy", 26 + idx * 18).attr("r", 4.5).attr("fill", col);
        svg.append("text").attr("x", width - 160).attr("y", 30 + idx * 18).attr("fill", axisColor).style("font-size", "11px").text(era);
      });
    }
    draw();
    window.addEventListener("themechange", draw);
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const res = window.LabResults || (await window.CantusLab.hydrateResults());
    if (res) buildEraTables(res);

    try {
      const [scatterData, netData] = await Promise.all([
        window.CantusLab.loadJSON("data/web_scatter_works.json"),
        window.CantusLab.loadJSON("data/web_networks.json"),
      ]);
      renderScatter(scatterData);
      renderZipf(netData);
    } catch (e) {
      console.error("Essay data load error:", e);
    }
  });
})();
