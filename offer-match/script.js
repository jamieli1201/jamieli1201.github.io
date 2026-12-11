"use strict";

// 2026, single filer, wage income only. The last bracket extends to the input cap.
const MAX_PAY = 500000;
const federal = [
  [0, .10], [12400, .12], [50400, .22], [105700, .24], [201775, .32], [256225, .35]
];
const california = [
  [0, .01], [11456, .02], [27157, .04], [42861, .06], [59498, .08],
  [75197, .093], [384109, .103], [460927, .113]
];
const newYork = [
  [0, .039], [8500, .044], [11700, .0515], [13900, .054], [80650, .059], [215400, .0685]
];
const city = [[0, .03078], [12000, .03762], [25000, .03819], [50000, .03876]];
const newJersey = [[0, .014], [20000, .0175], [35000, .035], [40000, .05525], [75000, .0637]];

function progressive(income, brackets) {
  let tax = 0;
  for (const [i, [start, rate]] of brackets.entries()) {
    if (income <= start) break;
    const end = brackets[i + 1]?.[0] ?? Infinity;
    tax += (Math.min(income, end) - start) * rate;
  }
  return tax;
}

function nyTax(gross, taxable) {
  // IT-2105-I, worksheets 7 and 8. Keep the phase-in fractions unrounded.
  const regular = progressive(taxable, newYork);
  if (gross <= 107650) return regular;
  if (taxable <= 215400) {
    const fraction = Math.min(1, (gross - 107650) / 50000);
    return regular + fraction * (taxable * .059 - regular);
  }
  return regular + 567 + 2047 * Math.min(1, (gross - 215400) / 50000);
}

function annualTaxes(gross, home) {
  const taxes = {
    federal: progressive(gross - 16100, federal),
    social: Math.min(gross, 184500) * .062,
    medicare: gross * .0145 + Math.max(0, gross - 200000) * .009
  };
  if (home === "sf") {
    const reduction = 6 * Math.ceil(Math.max(0, gross - 260778) / 2500);
    const credit = Math.max(0, 158 - reduction);
    taxes.ca = Math.max(0, progressive(gross - 5900, california) - credit);
    taxes.sdi = gross * .013;
  } else {
    const taxable = Math.max(0, gross - 8000);
    taxes.ny = nyTax(gross, taxable);
    taxes.pfl = Math.min(411.91, gross * .00432);
    if (home === "nyc") {
      const school = progressive(taxable, [[0, .00171], [12000, .00228]]);
      taxes.nyc = Math.max(0, progressive(taxable, city) - school - (gross <= 250000 ? 63 : 0));
    } else {
      // All wages are taxed in NY. Only the excess NJ liability remains.
      const njDue = gross <= 10000 ? 0 : progressive(gross - 1000, newJersey);
      taxes.nj = Math.max(0, njDue - taxes.ny);
    }
  }
  return taxes;
}

function evaluateOffer(offer, base = offer.base) {
  const gross = base + offer.extra;
  const manual = offer.mode === "manual";
  const taxes = manual ? {} : annualTaxes(gross, offer.home);
  const deductions = Object.values(taxes).reduce((sum, value) => sum + value, 0);
  const net = manual ? offer.net * (gross / offer.base) : (gross - deductions) / 12;
  const cash = net - offer.rent - offer.commute - offer.other;
  return { taxes, cash, net };
}

function salaryFloor(offer, targetCash) {
  // Search separately between tax cliffs. A single binary search could miss
  // a lower salary that works just before a credit expires or recapture starts.
  const cuts = [];
  if (offer.mode === "estimate") {
    if (offer.home === "sf") {
      for (let i = 0; i < 27; i++) cuts.push(260778 + i * 2500);
    } else {
      if (offer.home === "jc") cuts.push(10000);
      cuts.push(223400);
      if (offer.home === "nyc") cuts.push(250000);
    }
  }
  cuts.push(MAX_PAY);
  const meets = base => evaluateOffer(offer, base).cash >= targetCash - 1e-8;
  let low = 0;
  for (const cut of cuts) {
    let high = Math.floor(cut - offer.extra);
    if (high < low) continue;
    if (!meets(high)) {
      low = high + 1;
      continue;
    }
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (meets(mid)) high = mid;
      else low = mid + 1;
    }
    return low;
  }
  return null;
}

const locations = { sf: "San Francisco", nyc: "New York City", jc: "Jersey City", other: "Other" };
const methods = { estimate: "2026 estimate", manual: "Monthly net" };
const defaults = [
  { home: "sf", mode: "estimate", base: 115000, rent: 3100, commute: 100, other: 900 },
  { home: "nyc", mode: "estimate", base: 115000, rent: 3500, commute: 150, other: 900 }
];
const byId = id => document.getElementById(id);
const amounts = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const usd = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 0
});
const dollars = value => usd.format(Math.abs(value) < .5 ? 0 : value);
const offerName = index => index === 0 ? "Offer A" : "Offer B";
const storageKey = "offer-match.2026.v1";
const amountKeys = ["base", "net", "rent", "commute", "other", "bonus", "equity"];
const precise = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
let chosen = 1;

function addRow(container, key, label, options, unit) {
  const row = document.createElement("div");
  row.className = "paired";
  row.id = key + "-row";
  const title = document.createElement("span");
  title.textContent = label;
  if (unit) {
    const suffix = document.createElement("small");
    suffix.textContent = unit;
    title.append(suffix);
  }
  row.append(title);
  for (let i = 0; i < 2; i++) {
    const cell = document.createElement("div");
    const field = document.createElement(options ? "select" : "input");
    field.id = key + i;
    field.setAttribute("aria-label", [offerName(i), label, unit].filter(Boolean).join(" "));
    if (options) {
      for (const [value, name] of Object.entries(options)) field.add(new Option(name, value));
    } else {
      cell.className = "money";
      field.type = "text";
      field.inputMode = "decimal";
      field.autocomplete = "off";
      field.maxLength = 18;
      field.placeholder = "0";
    }
    cell.append(field);
    if (key === "home") {
      const work = document.createElement("small");
      work.id = "work" + i;
      field.setAttribute("aria-describedby", work.id);
      cell.append(work);
    }
    row.append(cell);
  }
  byId(container).append(row);
}

function buildInputs() {
  addRow("core", "home", "Live in", locations);
  addRow("core", "base", "Base salary", null, "per year");
  addRow("core", "mode", "Take-home pay", methods);
  addRow("core", "net", "Net from base", null, "per month");
  addRow("costs", "rent", "Rent", null, "per month");
  addRow("costs", "commute", "Commute", null, "per month");
  addRow("costs", "other", "Other costs", null, "per month");
  addRow("variable", "bonus", "Bonus", null, "per year");
  addRow("variable", "equity", "Vested equity", null, "per year");
}

function parseAmount(raw) {
  const value = raw.trim().replace(/^\$\s*/, "");
  if (!value) return raw.trim() ? NaN : 0;
  if (!/^(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{0,2})?$/.test(value)) return NaN;
  return Number(value.replaceAll(",", ""));
}

function markInvalid(field, message, errors) {
  field.setAttribute("aria-invalid", "true");
  field.setAttribute("aria-describedby", "invalid");
  errors.push(message);
}

function readOffer(i, errors) {
  const home = byId("home" + i).value;
  const mode = byId("mode" + i);
  const leftOther = mode.dataset.home === "other" && home !== "other";
  mode.dataset.home = home;
  mode.options[0].disabled = home === "other";
  if (home === "other") mode.value = "manual";
  else if (leftOther) mode.value = "estimate";
  byId("work" + i).textContent = {
    sf: "Work in SF", nyc: "Work in NYC", jc: "Work in NYC", other: "Use your net pay"
  }[home];
  const offer = { home, mode: mode.value };
  const manual = offer.mode === "manual";
  byId("net" + i).parentElement.hidden = !manual;
  for (const key of amountKeys) {
    const field = byId(key + i);
    field.removeAttribute("aria-invalid");
    field.removeAttribute("aria-describedby");
    if (key === "net" && !manual) continue;
    const value = parseAmount(field.value);
    offer[key] = value;
    const required = key === "base" || key === "net";
    if (!Number.isFinite(value) || value > MAX_PAY || (required && value === 0)) {
      const range = required ? "more than $0 and up to $500,000" : "$0 to $500,000";
      markInvalid(field, field.getAttribute("aria-label") + " must be " + range + ".", errors);
    }
  }
  if (manual && offer.net * 12 > offer.base + 1e-8) {
    markInvalid(byId("net" + i), offerName(i) + " monthly net exceeds the monthly base.", errors);
  }
  offer.extra = byId("include").checked ? offer.bonus + offer.equity : 0;
  if (offer.base + offer.extra > MAX_PAY) {
    markInvalid(byId("base" + i), offerName(i) + " total included pay must be $500,000 or less.", errors);
  }
  return offer;
}

function renderSummary(offers, results) {
  const gap = results[0].cash - results[1].cash;
  const leader = gap >= 0 ? 0 : 1;
  const even = Math.abs(gap) < .005;
  byId("gap").textContent = !even && Math.abs(gap) < 1 ? precise.format(Math.abs(gap)) : dollars(Math.abs(gap));
  byId("winner").textContent = even ? "Both offers leave the same amount."
    : offerName(leader) + " leaves you more after costs.";
  const bars = byId("bars");
  bars.replaceChildren();
  const largest = Math.max(1, ...results.map(result => Math.abs(result.cash)));
  results.forEach((result, i) => {
    const bar = document.createElement("div");
    bar.className = i === 0 ? "a" : "b";
    const label = document.createElement("div");
    label.className = "bar-label";
    const name = locations[offers[i].home];
    const amount = document.createElement("b");
    amount.textContent = precise.format(result.cash);
    label.append(offerName(i) + (name === "Other" ? "" : " · " + name), amount);
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = result.cash < 0 ? "deficit" : "";
    fill.style.width = Math.abs(result.cash) / largest * 100 + "%";
    track.append(fill);
    bar.append(label, track);
    bars.append(bar);
  });
  byId("basis").textContent = byId("include").checked
    ? "Includes bonus and equity averaged over 12 months."
    : "Base salary only. Bonus and equity excluded.";
}

function renderThresholds(offers, results) {
  const offer = offers[chosen];
  const target = results[1 - chosen].cash;
  const salary = salaryFloor(offer, target);
  const rent = Math.floor(results[chosen].net - offer.commute - offer.other - target + 1e-8);
  byId("match").textContent = "To match " + offerName(1 - chosen) + " at " + precise.format(target) + " left per month, adjust either salary or rent.";
  byId("salary-result").textContent = salary === null ? "Over pay limit" : dollars(salary);
  byId("rent-result").textContent = rent < 0 ? "Even $0 falls short" : dollars(rent);
  const notes = [];
  if (salary === null) notes.push("No match within the $500,000 total pay limit.");
  if (offer.mode === "manual") notes.push("Salary uses your current net-to-gross ratio. Update monthly net if your base changes.");
  else notes.push("Salary uses 2026 single-filer estimates.");
  byId("solver-note").textContent = notes.join(" ");
}

function renderLedger(offers, results) {
  const ledger = byId("ledger");
  ledger.replaceChildren();
  function row(label, values, style = "") {
    const tr = ledger.insertRow();
    tr.className = style;
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = label;
    tr.append(th);
    for (const value of values) tr.insertCell().textContent = value == null ? "—" : dollars(value);
  }
  row("Base salary", offers.map(o => o.base / 12));
  if (byId("include").checked) {
    row("Bonus", offers.map(o => o.bonus / 12));
    row("Vested equity", offers.map(o => o.equity / 12));
  }
  const taxLabels = {
    federal: "Federal income tax", social: "Social Security", medicare: "Medicare",
    ca: "California tax", sdi: "CA disability insurance", ny: "New York State tax",
    pfl: "NY paid family leave", nyc: "NYC tax after credits", nj: "NJ tax after NY credit"
  };
  for (const [key, label] of Object.entries(taxLabels)) {
    if (!results.some(r => key in r.taxes)) continue;
    row(label, results.map(r => key in r.taxes ? r.taxes[key] / 12 : null), "tax");
  }
  row("Take-home pay", results.map(r => r.net), "subtotal");
  row("Rent", offers.map(o => o.rent));
  row("Commute", offers.map(o => o.commute));
  row("Other costs", offers.map(o => o.other));
  row("Cash left", results.map(r => r.cash), "subtotal");
}

function update() {
  const errors = [];
  const offers = [readOffer(0, errors), readOffer(1, errors)];
  byId("net-row").hidden = offers.every(o => o.mode === "estimate");
  const invalid = errors.length > 0;
  byId("invalid").hidden = !invalid;
  byId("invalid").textContent = errors[0] || "";
  byId("results").hidden = invalid;
  byId("breakdown").hidden = invalid;
  for (const button of document.querySelectorAll("[data-target]")) {
    button.setAttribute("aria-pressed", Number(button.dataset.target) === chosen);
  }
  if (invalid) return;
  const results = offers.map(offer => evaluateOffer(offer));
  renderSummary(offers, results);
  renderThresholds(offers, results);
  renderLedger(offers, results);
}

function loadValues(offers, include, target) {
  offers.forEach((offer, i) => {
    byId("home" + i).value = offer.home;
    byId("mode" + i).value = offer.mode;
    for (const key of amountKeys) byId(key + i).value = amounts.format(offer[key] ?? 0);
  });
  chosen = target;
  byId("include").checked = include;
  byId("extras").open = include || offers.some(o => o.bonus || o.equity);
  update();
}

function storageWarning() {
  const message = byId("storage-note");
  message.hidden = false;
  message.textContent = "Browser storage is unavailable. Changes may not persist.";
}

function save() {
  try {
    if (!byId("remember").checked) {
      localStorage.removeItem(storageKey);
      return;
    }
    if (!byId("invalid").hidden) return;
    const offers = [0, 1].map(i => {
      const offer = { home: byId("home" + i).value, mode: byId("mode" + i).value };
      for (const key of amountKeys) {
        offer[key] = key === "net" && offer.mode === "estimate" ? 0 : parseAmount(byId(key + i).value);
      }
      return offer;
    });
    localStorage.setItem(storageKey, JSON.stringify({ offers, include: byId("include").checked, chosen }));
  } catch {
    storageWarning();
  }
}

function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (saved && Array.isArray(saved.offers) && saved.offers.length === 2 &&
        saved.offers.every(o => o && Object.hasOwn(locations, o.home) && Object.hasOwn(methods, o.mode)
          && amountKeys.every(key => Number.isFinite(o[key]))) &&
        [0, 1].includes(saved.chosen) && typeof saved.include === "boolean") {
      byId("remember").checked = true;
      loadValues(saved.offers, saved.include, saved.chosen);
      return;
    }
  } catch {
    storageWarning();
  }
  loadValues(defaults, false, 1);
}

function start() {
  buildInputs();
  restore();
  const inputs = document.querySelector(".inputs");
  inputs.addEventListener("input", event => {
    update();
    if (byId("remember").checked || event.target === byId("remember")) save();
  });
  inputs.addEventListener("focusin", event => {
    const field = event.target;
    if (field.type === "text") {
      const value = parseAmount(field.value);
      if (Number.isFinite(value)) field.value = value ? String(value) : "";
    }
  });
  inputs.addEventListener("focusout", event => {
    const field = event.target;
    if (field.type === "text") {
      const value = parseAmount(field.value);
      if (Number.isFinite(value)) field.value = amounts.format(value);
    }
  });
  for (const button of document.querySelectorAll("[data-target]")) {
    button.addEventListener("click", () => {
      chosen = Number(button.dataset.target);
      update();
      if (byId("remember").checked) save();
    });
  }
  byId("reset").addEventListener("click", () => {
    byId("remember").checked = false;
    loadValues(defaults, false, 1);
    save();
  });
}

start();
