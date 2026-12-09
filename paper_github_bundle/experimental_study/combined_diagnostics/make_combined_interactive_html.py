#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create an interactive HTML scatter explorer for combined experimental diagnostics.

Input files are the CSVs written by aggregate_experimental_combined_diagnostics.py:

  - experimental_combined_diagnostics_wide.csv
  - experimental_combined_diagnostics_long.csv

The output HTML is self-contained and uses vanilla JavaScript/SVG, so it can
be opened directly in a browser without a Python server or external packages.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List


PREFERRED_WIDE_X = [
    "rank", "stable_rank", "kappa_eff", "log10_kappa_eff",
    "n_phi", "k", "neg_t", "xB", "t", "Q2", "study_year",
]
PREFERRED_WIDE_Y = [
    "total_scaled_replica_variance", "log10_total_scaled_replica_variance",
    "total_replica_variance", "Delta2", "Delta2_vs_km15", "rank",
    "stable_rank", "kappa_eff", "log10_kappa_eff", "n_phi",
]
PREFERRED_LONG_X = [
    "log10_constraint_strength", "constraint_strength",
    "visibility", "rank", "stable_rank",
    "kappa_eff", "log10_kappa_eff", "n_phi", "k", "neg_t", "xB", "t", "Q2",
]
PREFERRED_LONG_Y = [
    "delta2", "log10_delta2", "delta2_vs_km15",
    "scaled_replica_variance", "log10_scaled_replica_variance",
    "replica_variance",
    "scaled_variance", "log10_scaled_variance", "var_cff", "std_cff",
    "scaled_std", "abs_scaled_bias_vs_km15", "scaled_bias_vs_km15",
    "mean_cff", "visibility", "constraint_strength",
]

# These are exact aliases or simple deterministic transforms of kept columns:
#   scaled_mse_proxy == Delta2
#   scaled_mse_term  == delta2
#   scaled_rmse_proxy == sqrt(Delta2)
#   one_minus_visibility == 1 - visibility
REDUNDANT_METRICS = {
    "scaled_mse_proxy",
    "scaled_mse_term",
    "scaled_rmse_proxy",
    "one_minus_visibility",
}
BOOKKEEPING_NUMERIC_COLUMNS = {
    "n_replicas",
    "cff_index",
}


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Build an interactive HTML explorer from combined experimental diagnostic CSVs."
    )
    p.add_argument("--wide-csv",
                   default=str(here / "combined_experimental_sweep" / "analysis" / "experimental_combined_diagnostics_wide.csv"),
                   help="Combined experimental wide CSV.")
    p.add_argument("--long-csv",
                   default=str(here / "combined_experimental_sweep" / "analysis" / "experimental_combined_diagnostics_long.csv"),
                   help="Combined experimental long CSV.")
    p.add_argument("--out", default=str(here / "combined_experimental_sweep" / "analysis" / "experimental_combined_interactive_diagnostics.html"),
                   help="Output HTML path. Default: <wide csv dir>/interactive_diagnostics.html")
    return p.parse_args()


def _coerce(value: str):
    if value is None or value == "":
        return None
    try:
        x = float(value)
    except ValueError:
        return value
    if not math.isfinite(x):
        return None
    if x.is_integer() and abs(x) < 2**53:
        return int(x)
    return x


def read_csv(path: str) -> List[Dict]:
    with open(path, newline="") as f:
        rows = [{k: _coerce(v) for k, v in row.items()} for row in csv.DictReader(f)]
    for row in rows:
        if isinstance(row.get("t"), (int, float)):
            row["neg_t"] = -float(row["t"])
    return rows


def numeric_columns(rows: List[Dict]) -> List[str]:
    if not rows:
        return []
    cols = []
    for key in rows[0].keys():
        vals = [r.get(key) for r in rows if r.get(key) is not None]
        if vals and all(isinstance(v, (int, float)) for v in vals):
            cols.append(key)
    return cols


def ordered_columns(cols: List[str], preferred: List[str]) -> List[str]:
    seen = set()
    out = []
    for c in preferred:
        if c in cols and c not in seen:
            out.append(c)
            seen.add(c)
    for c in cols:
        if c not in seen:
            out.append(c)
    return out


def visible_numeric_columns(rows: List[Dict]) -> List[str]:
    hidden = REDUNDANT_METRICS | BOOKKEEPING_NUMERIC_COLUMNS
    return [c for c in numeric_columns(rows) if c not in hidden]


def main():
    args = parse_args()
    build_html(args.wide_csv, args.long_csv, args.out)


def build_html(wide_csv: str, long_csv: str, out: str) -> None:
    wide = read_csv(wide_csv)
    long = read_csv(long_csv)

    payload = {
        "wide": wide,
        "long": long,
        "wideMetrics": ordered_columns(visible_numeric_columns(wide), PREFERRED_WIDE_X),
        "wideYMetrics": ordered_columns(visible_numeric_columns(wide), PREFERRED_WIDE_Y),
        "longMetrics": ordered_columns(visible_numeric_columns(long), PREFERRED_LONG_X),
        "longYMetrics": ordered_columns(visible_numeric_columns(long), PREFERRED_LONG_Y),
        "wideFilterMetrics": ordered_columns(visible_numeric_columns(wide), PREFERRED_WIDE_X),
        "longFilterMetrics": ordered_columns(visible_numeric_columns(long), PREFERRED_LONG_X),
    }

    out = out or os.path.join(
        os.path.dirname(wide_csv) or ".",
        "interactive_diagnostics.html",
    )
    Path(os.path.dirname(out) or ".").mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(out, "w") as f:
        f.write(html)
    print(f"Wrote {out}")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Combined Experimental Diagnostics Explorer</title>
<style>
  :root {
    color-scheme: light;
    --bg: #f7f7f4;
    --panel: #ffffff;
    --ink: #1f2933;
    --muted: #697386;
    --line: #d7dce2;
  }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--ink);
  }
  header {
    padding: 18px 24px 10px;
  }
  h1 {
    margin: 0 0 4px;
    font-size: 21px;
    font-weight: 650;
  }
  .note {
    color: var(--muted);
    font-size: 13px;
  }
  .wrap {
    display: grid;
    grid-template-columns: 320px minmax(600px, 1fr);
    gap: 16px;
    padding: 0 24px 24px;
  }
  .controls, .plot-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
  }
  .controls {
    padding: 14px;
    align-self: start;
  }
  label {
    display: block;
    font-size: 12px;
    font-weight: 650;
    margin: 12px 0 4px;
  }
  select, input {
    width: 100%;
    box-sizing: border-box;
    padding: 7px 8px;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: #fff;
    color: var(--ink);
  }
  .filter-block {
    margin-top: 14px;
    padding-top: 10px;
    border-top: 1px solid var(--line);
  }
  .filter-title {
    font-size: 12px;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 6px;
  }
  .filter-row {
    display: grid;
    grid-template-columns: 1.25fr 0.75fr 0.75fr;
    gap: 6px;
    margin-bottom: 7px;
  }
  .filter-row label {
    margin: 0 0 3px;
    font-size: 10.5px;
    color: var(--muted);
  }
  .row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .check {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 12px;
    color: var(--muted);
    font-size: 13px;
  }
  .check input {
    width: auto;
  }
  .plot-card {
    padding: 12px;
    min-height: 690px;
  }
  svg {
    width: 100%;
    height: 650px;
    display: block;
  }
  .axis text {
    fill: var(--muted);
    font-size: 11px;
  }
  .axis path, .axis line, .grid line {
    stroke: var(--line);
  }
  .point {
    opacity: 0.76;
    stroke: #20252b;
    stroke-width: 0.4;
    cursor: crosshair;
  }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(20, 25, 31, 0.94);
    color: white;
    padding: 8px 9px;
    border-radius: 6px;
    font-size: 12px;
    max-width: 340px;
    display: none;
    z-index: 10;
    white-space: pre-line;
  }
  .stats {
    display: flex;
    gap: 18px;
    color: var(--muted);
    font-size: 13px;
    padding: 4px 8px 0;
  }
  .legend {
    color: var(--muted);
    font-size: 12px;
    padding: 2px 8px;
  }
</style>
</head>
<body>
<header>
  <h1>Combined Experimental Diagnostics Explorer</h1>
  <div class="note">Interactive scatter plots from one-job-per-point experimental Jacobian/extraction diagnostics. Switch between global rows and per-CFF rows, then filter by CFF, phi-count, beam energy, or any numeric metric.</div>
</header>
<main class="wrap">
  <aside class="controls">
    <label for="table">Data rows</label>
    <select id="table">
      <option value="wide">Global rows: one point per kinematic point</option>
      <option value="long">CFF rows: one point per kinematic point and CFF</option>
    </select>

    <label for="cff">CFF</label>
    <select id="cff"></select>

    <div class="row">
      <div>
        <label for="point">Point index</label>
        <select id="point"></select>
      </div>
      <div>
        <label for="color">Color by</label>
        <select id="color"></select>
      </div>
    </div>

    <label for="xmetric">X metric</label>
    <select id="xmetric"></select>

    <label for="ymetric">Y metric</label>
    <select id="ymetric"></select>

    <div class="row">
      <label class="check"><input type="checkbox" id="logx"> log10 x</label>
      <label class="check"><input type="checkbox" id="logy"> log10 y</label>
    </div>

    <div class="filter-block">
      <div class="filter-title">Numeric Filters</div>
      <div class="filter-row">
        <div><label for="filterMetric1">Metric</label><select id="filterMetric1"></select></div>
        <div><label for="filterMin1">Min</label><input id="filterMin1" type="number" step="any" placeholder="any"></div>
        <div><label for="filterMax1">Max</label><input id="filterMax1" type="number" step="any" placeholder="any"></div>
      </div>
      <div class="filter-row">
        <div><label for="filterMetric2">Metric</label><select id="filterMetric2"></select></div>
        <div><label for="filterMin2">Min</label><input id="filterMin2" type="number" step="any" placeholder="any"></div>
        <div><label for="filterMax2">Max</label><input id="filterMax2" type="number" step="any" placeholder="any"></div>
      </div>
      <div class="filter-row">
        <div><label for="filterMetric3">Metric</label><select id="filterMetric3"></select></div>
        <div><label for="filterMin3">Min</label><input id="filterMin3" type="number" step="any" placeholder="any"></div>
        <div><label for="filterMax3">Max</label><input id="filterMax3" type="number" step="any" placeholder="any"></div>
      </div>
    </div>
  </aside>

  <section class="plot-card">
    <div class="stats" id="stats"></div>
    <svg id="plot" viewBox="0 0 1000 650" role="img"></svg>
    <div class="legend" id="legend"></div>
  </section>
</main>
<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __DATA__;
const controls = {
  table: document.getElementById("table"),
  cff: document.getElementById("cff"),
  point: document.getElementById("point"),
  color: document.getElementById("color"),
  xmetric: document.getElementById("xmetric"),
  ymetric: document.getElementById("ymetric"),
  logx: document.getElementById("logx"),
  logy: document.getElementById("logy"),
  filterMetric1: document.getElementById("filterMetric1"),
  filterMin1: document.getElementById("filterMin1"),
  filterMax1: document.getElementById("filterMax1"),
  filterMetric2: document.getElementById("filterMetric2"),
  filterMin2: document.getElementById("filterMin2"),
  filterMax2: document.getElementById("filterMax2"),
  filterMetric3: document.getElementById("filterMetric3"),
  filterMin3: document.getElementById("filterMin3"),
  filterMax3: document.getElementById("filterMax3")
};
const svg = document.getElementById("plot");
const tooltip = document.getElementById("tooltip");
const statsEl = document.getElementById("stats");
const legendEl = document.getElementById("legend");
const colors = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2", "#be123c", "#4d7c0f", "#7c3aed", "#c2410c", "#0369a1"];

function rows() {
  return controls.table.value === "wide" ? DATA.wide : DATA.long;
}

function metrics(kind) {
  if (controls.table.value === "wide") {
    return kind === "y" ? DATA.wideYMetrics : DATA.wideMetrics;
  }
  return kind === "y" ? DATA.longYMetrics : DATA.longMetrics;
}

function filterMetrics() {
  return controls.table.value === "wide" ? DATA.wideFilterMetrics : DATA.longFilterMetrics;
}

function uniq(arr) {
  return Array.from(new Set(arr.filter(v => v !== null && v !== undefined))).sort((a, b) => String(a).localeCompare(String(b), undefined, {numeric: true}));
}

function fillSelect(sel, values, current, allLabel="All") {
  sel.innerHTML = "";
  const all = document.createElement("option");
  all.value = "__ALL__";
  all.textContent = allLabel;
  sel.appendChild(all);
  values.forEach(v => {
    const opt = document.createElement("option");
    opt.value = String(v);
    opt.textContent = String(v);
    sel.appendChild(opt);
  });
  if ([...sel.options].some(o => o.value === String(current))) {
    sel.value = String(current);
  }
}

function fillMetricSelect(sel, values, current) {
  sel.innerHTML = "";
  values.forEach(v => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    sel.appendChild(opt);
  });
  if (values.includes(current)) sel.value = current;
}

function fillFilterMetricSelect(sel, values, current) {
  sel.innerHTML = "";
  const off = document.createElement("option");
  off.value = "__NONE__";
  off.textContent = "No filter";
  sel.appendChild(off);
  values.forEach(v => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    sel.appendChild(opt);
  });
  if (values.includes(current)) sel.value = current;
}

function refreshControls() {
  const r = rows();
  const old = Object.fromEntries(Object.entries(controls).map(([k, el]) => [k, el.value]));
  fillSelect(controls.point, uniq(r.map(d => d.point_index)), old.point, "All points");

  if (controls.table.value === "long") {
    controls.cff.disabled = false;
    fillSelect(controls.cff, uniq(r.map(d => d.cff_name)), old.cff, "All CFFs");
  } else {
    controls.cff.innerHTML = "<option value='__ALL__'>Not applicable</option>";
    controls.cff.disabled = true;
  }

  const desiredColorChoices = controls.table.value === "long"
    ? ["Q2", "k", "n_phi", "xB", "neg_t", "study_year", "cff_name", "point_index"]
    : ["Q2", "k", "n_phi", "xB", "neg_t", "study_year", "point_index"];
  const available = new Set(r.flatMap(d => Object.keys(d)));
  const colorChoices = desiredColorChoices.filter(v => available.has(v));
  controls.color.innerHTML = "";
  colorChoices.forEach(v => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    controls.color.appendChild(opt);
  });
  if (colorChoices.includes(old.color)) controls.color.value = old.color;

  const xms = metrics("x");
  const yms = metrics("y");
  fillMetricSelect(controls.xmetric, xms, old.xmetric || (controls.table.value === "wide" ? "stable_rank" : "log10_constraint_strength"));
  fillMetricSelect(controls.ymetric, yms, old.ymetric || (controls.table.value === "wide" ? "Delta2" : "delta2"));

  const fms = filterMetrics();
  fillFilterMetricSelect(controls.filterMetric1, fms, old.filterMetric1);
  fillFilterMetricSelect(controls.filterMetric2, fms, old.filterMetric2);
  fillFilterMetricSelect(controls.filterMetric3, fms, old.filterMetric3);
}

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function filteredRows() {
  let r = rows().slice();
  if (controls.point.value !== "__ALL__") r = r.filter(d => String(d.point_index) === controls.point.value);
  if (controls.table.value === "long" && controls.cff.value !== "__ALL__") {
    r = r.filter(d => String(d.cff_name) === controls.cff.value);
  }
  for (let i = 1; i <= 3; i++) {
    const metric = controls[`filterMetric${i}`].value;
    if (metric === "__NONE__") continue;
    const minRaw = controls[`filterMin${i}`].value;
    const maxRaw = controls[`filterMax${i}`].value;
    const minVal = minRaw === "" ? -Infinity : Number(minRaw);
    const maxVal = maxRaw === "" ? Infinity : Number(maxRaw);
    r = r.filter(d => isNum(d[metric]) && d[metric] >= minVal && d[metric] <= maxVal);
  }
  return r;
}

function transform(v, log) {
  if (!isNum(v)) return NaN;
  if (!log) return v;
  return v > 0 ? Math.log10(v) : NaN;
}

function extent(vals) {
  const finite = vals.filter(Number.isFinite);
  if (!finite.length) return [0, 1];
  let lo = Math.min(...finite), hi = Math.max(...finite);
  if (lo === hi) {
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.1 : 1;
    lo -= pad; hi += pad;
  }
  const pad = 0.04 * (hi - lo);
  return [lo - pad, hi + pad];
}

function scale(v, lo, hi, a, b) {
  return a + (v - lo) * (b - a) / (hi - lo);
}

function clearSvg() {
  while (svg.firstChild) svg.removeChild(svg.firstChild);
}

function el(name, attrs={}, text=null) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
  if (text !== null) e.textContent = text;
  return e;
}

function tickValues(lo, hi, n=6) {
  const out = [];
  for (let i = 0; i < n; i++) out.push(lo + i * (hi - lo) / (n - 1));
  return out;
}

function fmt(v) {
  if (!Number.isFinite(v)) return "";
  if (Math.abs(v) >= 1000 || Math.abs(v) < 0.01 && v !== 0) return v.toExponential(2);
  return v.toFixed(3).replace(/\.?0+$/, "");
}

function drawAxes(xlo, xhi, ylo, yhi, xLabel, yLabel) {
  const left = 88, right = 958, top = 35, bottom = 575;
  svg.appendChild(el("rect", {x:left, y:top, width:right-left, height:bottom-top, fill:"#fff", stroke:"#d7dce2"}));

  tickValues(xlo, xhi).forEach(t => {
    const x = scale(t, xlo, xhi, left, right);
    svg.appendChild(el("line", {x1:x, x2:x, y1:top, y2:bottom, stroke:"#edf0f3"}));
    svg.appendChild(el("text", {x:x, y:bottom+22, "text-anchor":"middle", fill:"#697386", "font-size":"12"}, fmt(t)));
  });
  tickValues(ylo, yhi).forEach(t => {
    const y = scale(t, ylo, yhi, bottom, top);
    svg.appendChild(el("line", {x1:left, x2:right, y1:y, y2:y, stroke:"#edf0f3"}));
    svg.appendChild(el("text", {x:left-10, y:y+4, "text-anchor":"end", fill:"#697386", "font-size":"12"}, fmt(t)));
  });

  svg.appendChild(el("text", {x:(left+right)/2, y:630, "text-anchor":"middle", fill:"#1f2933", "font-size":"15", "font-weight":"650"}, xLabel));
  const yt = el("text", {x:22, y:(top+bottom)/2, "text-anchor":"middle", fill:"#1f2933", "font-size":"15", "font-weight":"650", transform:`rotate(-90 22 ${(top+bottom)/2})`}, yLabel);
  svg.appendChild(yt);
  return {left, right, top, bottom};
}

function colorMap(rows, key) {
  const cats = uniq(rows.map(d => d[key]));
  const map = new Map(cats.map((c, i) => [String(c), colors[i % colors.length]]));
  return {cats, map};
}

function colorInterpolator(v) {
  v = Math.max(0, Math.min(1, v));
  const stops = [
    [37, 99, 235],
    [20, 184, 166],
    [250, 204, 21],
    [234, 88, 12],
    [190, 18, 60]
  ];
  const scaled = v * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const a = stops[i], b = stops[i + 1];
  const rgb = a.map((x, k) => Math.round(x + f * (b[k] - x)));
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

function colorSpec(rows, key) {
  const vals = rows.map(d => d[key]);
  const numeric = vals.some(isNum) && vals.every(v => v === null || v === undefined || isNum(v));
  if (numeric) {
    const finite = vals.filter(isNum);
    let lo = Math.min(...finite), hi = Math.max(...finite);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      lo = 0; hi = 1;
    }
    if (lo === hi) hi = lo + 1;
    return {
      kind: "numeric",
      lo, hi,
      color: row => {
        const v = row[key];
        if (!isNum(v)) return "#9ca3af";
        return colorInterpolator((v - lo) / (hi - lo));
      },
      legend: `${key}: ${fmt(lo)} → ${fmt(hi)}`
    };
  }

  const {cats, map} = colorMap(rows, key);
  return {
    kind: "categorical",
    color: row => map.get(String(row[key])) || "#2563eb",
    legend: `Color: ${key}  |  ` + cats.map(c => `${c}`).join(" · ")
  };
}

function render() {
  clearSvg();
  const raw = filteredRows();
  const xKey = controls.xmetric.value;
  const yKey = controls.ymetric.value;
  const prepared = raw.map(d => ({
    row: d,
    x: transform(d[xKey], controls.logx.checked),
    y: transform(d[yKey], controls.logy.checked)
  })).filter(d => Number.isFinite(d.x) && Number.isFinite(d.y));

  statsEl.textContent = `${prepared.length} plotted rows (${raw.length} after filters)`;
  if (!prepared.length) {
    svg.appendChild(el("text", {x:500, y:320, "text-anchor":"middle", fill:"#697386", "font-size":"18"}, "No finite data for this selection"));
    legendEl.textContent = "";
    return;
  }

  const [xlo, xhi] = extent(prepared.map(d => d.x));
  const [ylo, yhi] = extent(prepared.map(d => d.y));
  const xLabel = (controls.logx.checked ? "log10 " : "") + xKey;
  const yLabel = (controls.logy.checked ? "log10 " : "") + yKey;
  const box = drawAxes(xlo, xhi, ylo, yhi, xLabel, yLabel);
  const colorBy = controls.color.value;
  const colorInfo = colorSpec(prepared.map(d => d.row), colorBy);
  legendEl.textContent = colorInfo.legend;

  prepared.forEach(d => {
    const cx = scale(d.x, xlo, xhi, box.left, box.right);
    const cy = scale(d.y, ylo, yhi, box.bottom, box.top);
    const color = colorInfo.color(d.row);
    const c = el("circle", {class:"point", cx, cy, r:4.2, fill:color});
    c.addEventListener("mousemove", ev => {
      const r = d.row;
      const lines = [
        `point: ${r.point_index}    n_phi: ${r.n_phi}`,
        `k: ${r.k}    Q2: ${r.Q2}`,
        `t: ${r.t}    xB: ${r.xB}`,
      ];
      if (r.cff_name !== undefined) lines.push(`CFF: ${r.cff_name}`);
      lines.push(`${colorBy}: ${r[colorBy]}`);
      lines.push(`${xKey}: ${r[xKey]}`);
      lines.push(`${yKey}: ${r[yKey]}`);
      tooltip.textContent = lines.join("\n");
      tooltip.style.display = "block";
      tooltip.style.left = (ev.clientX + 14) + "px";
      tooltip.style.top = (ev.clientY + 12) + "px";
    });
    c.addEventListener("mouseleave", () => tooltip.style.display = "none");
    svg.appendChild(c);
  });
}

Object.values(controls).forEach(ctrl => {
  ctrl.addEventListener("change", () => {
    if (ctrl === controls.table) refreshControls();
    render();
  });
  if (ctrl.tagName === "INPUT") {
    ctrl.addEventListener("input", render);
  }
});

refreshControls();
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
