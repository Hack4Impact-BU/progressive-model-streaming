// Page glue: wires the format picker, the drawing pad, the chart and the
// mosaics to the protocol functions in decode.js.

import { streamModel, applyPlane, dequantize } from './decode.js';
import { forward, softmax, argmax } from './nn.js';

const $ = sel => document.querySelector(sel);
// One line per format on the chart; color follows the format.
// `order` puts the baseline first in the legend and table, matching the picker.
const FORMATS = {
  whole: { name: '8-bit baseline', short: 'baseline', slot: 2, order: 0 },
  bitplanes: { name: 'Progressive bitplanes', short: 'progressive', slot: 1, order: 1 },
};
const PLANE_NAMES = ['MSB', '2nd', '3rd', '4th', '5th', '6th', '7th', 'LSB'];
const popcount = m => [...Array(8).keys()].reduce((n, j) => n + ((m >> j) & 1), 0);

// ── state ────────────────────────────────────────────────────────────────────
let current = null;          // the run currently streaming
let runs = [];               // latest run of each format
let abort = null;
let query = null;            // the drawing as it was when Stream model was pressed (784 pixels), or null

// ── errors: show them on the page without killing the stream ────────────────
const shownErrors = new Set();
function showError(err) {
  const msg = err?.message ?? String(err);
  if (shownErrors.has(msg)) return;
  shownErrors.add(msg);
  const box = $('#errors');
  box.hidden = false;
  box.textContent = [...shownErrors].join('\n');
  console.error(err);
}
function clearErrors() { shownErrors.clear(); $('#errors').hidden = true; }
function attempt(fn) { try { return fn(); } catch (e) { showError(e); return undefined; } }

// ── streaming ────────────────────────────────────────────────────────────────
async function startRun() {
  abort?.abort();
  clearErrors();
  // Read the drawing now. It stays fixed for this run; drawing more doesn't
  // change the chart until Stream model is pressed again.
  query = padToInput();
  const format = new FormData($('#controls')).get('format');
  const run = {
    format, ...FORMATS[format],
    snapshots: [],           // the model as it stood after each refresh
    points: [],              // those snapshots scored on the drawing
    t0: performance.now(), bytes: 0, wireBytes: 0, totalBytes: null, firstAt: null, doneAt: null,
    layers: null,
  };
  runs = [...runs.filter(r => r.format !== format), run]          // replace this format's old run
    .sort((a, b) => a.order - b.order);
  current = run;
  runs.forEach(scoreRun);      // re-score the other format's run on this drawing, so the two compare
  renderPreds(null);
  $('#log').innerHTML = '';
  clearMosaic('#planeMosaic'); clearMosaic('#reconMosaic');
  $('#planeLabel').textContent = ''; $('#reconLabel').textContent = '';
  renderChart(); renderTable();

  abort = new AbortController();
  setStatus(run);
  try {
    await streamModel(`/model?format=${format}`, (kind, layer, plane, payload) => onFrame(run, kind, layer, plane, payload),
                      abort.signal, n => { run.wireBytes += n; setStatus(run); renderChart(); });
    run.doneAt = performance.now() - run.t0;
    renderChart();
  } catch (err) {
    if (err.name !== 'AbortError') showError(err);
    else log(run, 'stopped');
  }
  setStatus(run, true);
  renderTable();
}

function onFrame(run, kind, L, k, payload) {
  run.bytes += 7 + payload.length;
  const kb = (run.bytes / 1024).toFixed(1);

  if (kind === 0) {
    const header = JSON.parse(new TextDecoder().decode(payload));
    run.totalBytes = 7 + payload.length + header.modelBytes;
    run.layers = header.layers.map(l => ({
      rows: l.rows, cols: l.cols, b: l.b,
      lo: Float64Array.from(l.lo), scale: Float64Array.from(l.scale),
      qAcc: new Uint8Array(l.rows * l.cols), known: 0,
    }));
    log(run, `${kb.padStart(6)} KB  header: ${header.layers.map(l => `${l.rows}×${l.cols}`).join(', ')} · ` +
             `${(header.modelBytes / 1024).toFixed(1)} KB of weights to come`);
    renderChart();
    return;
  }

  const layer = run.layers[L];
  if (kind === 1) {
    attempt(() => { applyPlane(layer.qAcc, payload, k); layer.known |= 0x80 >> k; });
    log(run, `${kb.padStart(6)} KB  layer ${L + 1} · plane ${k} (${PLANE_NAMES[k]}) · ${payload.length} B`);
    if (L === 0) {
      drawPlaneMosaic(payload, layer.cols);
      $('#planeLabel').textContent = `(plane ${k}, ${PLANE_NAMES[k]})`;
      const W = attempt(() => dequantize(layer, layer.known));
      if (W) {
        drawWeightMosaic(W, layer.cols);
        $('#reconLabel').textContent = `(${popcount(layer.known)} of 8 bits)`;
      }
    }
  } else if (kind === 2) {
    // baseline: the whole 8-bit layer at once, so every bit is known
    layer.qAcc.set(payload);
    layer.known = 0xff;
    $('#planeLabel').textContent = '(none)';
    log(run, `${kb.padStart(6)} KB  layer ${L + 1} · all 8 bits · ${(payload.length / 1024).toFixed(1)} KB`);
    if (L === 0) {
      const W = attempt(() => dequantize(layer, layer.known));
      if (W) {
        drawWeightMosaic(W, layer.cols);
        $('#reconLabel').textContent = '(8 of 8 bits)';
      }
    }
  }
  refresh(run);
}

// Rebuild the model from whatever we have so far and score it on the drawing.
function refresh(run) {
  // only once every layer has the same precision: one point per complete plane
  const prec = run.layers.map(l => l.known);
  if (!prec[0] || prec.some(p => p !== prec[0])) return;
  const layers = attempt(() => run.layers.map(l => ({
    W: dequantize(l, l.known), b: l.b, rows: l.rows, cols: l.cols,
  })));
  if (!layers || layers.some(l => !(l.W instanceof Float32Array) || l.W.length !== l.rows * l.cols)) {
    if (layers) showError(new Error('dequantize() must return a Float32Array with rows*cols entries'));
    return;
  }
  run.model = layers;
  const t = performance.now() - run.t0;
  const bits = popcount(run.layers[0].known);
  if (run.firstAt === null) run.firstAt = { t, bytes: run.bytes };
  run.snapshots.push({ bytes: run.bytes, t, bits, model: layers });
  scoreRun(run);
  renderChart(); renderTable(); setStatus(run);
  if (run === current) renderPreds(query ? softmax(forward(layers, query)) : null);
}

// Score every snapshot of a run on the current drawing: the model's top guess
// and how confident it is in that guess.
function scoreRun(run) {
  run.points = query ? run.snapshots.map(s => {
    const p = softmax(forward(s.model, query));
    const digit = argmax(p);
    return { bytes: s.bytes, t: s.t, bits: s.bits, digit, conf: p[digit] };
  }) : [];
}

function setStatus(run, finished = false) {
  if (run !== current) return;
  const t = ((performance.now() - run.t0) / 1000).toFixed(1);
  const total = run.totalBytes ? ` of ${(run.totalBytes / 1024).toFixed(1)}` : '';
  const prec = run.layers?.[0] ? `${popcount(run.layers[0].known)} / 8 bits` : '—';
  // wireBytes counts bytes as they arrive, so progress shows even mid-frame
  $('#status').textContent = `${finished ? 'done' : 'streaming'} · ${(run.wireBytes / 1024).toFixed(1)}${total} KB · ` +
                             `${t}s · precision ${prec}`;
}

function log(run, line) {
  if (run !== current) return;
  const li = document.createElement('li');
  li.textContent = line;
  $('#log').prepend(li);
}

// ── mosaics: the first layer's 128 neurons, each a 28×28 tile ────────────────
const TILE = 28, GAP = 1, TILES_X = 16;
function clearMosaic(sel) {
  const c = $(sel), ctx = c.getContext('2d');
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, c.width, c.height);
}
function paintTiles(sel, nTiles, valueAt) {
  const c = $(sel), ctx = c.getContext('2d');
  const img = ctx.createImageData(c.width, c.height);
  for (let t = 0; t < nTiles; t++) {
    const ox = (t % TILES_X) * (TILE + GAP), oy = Math.floor(t / TILES_X) * (TILE + GAP);
    for (let p = 0; p < TILE * TILE; p++) {
      const v = valueAt(t, p);                            // 0..255
      const idx = ((oy + Math.floor(p / TILE)) * c.width + ox + (p % TILE)) * 4;
      img.data[idx] = img.data[idx + 1] = img.data[idx + 2] = v;
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}
function drawPlaneMosaic(packed, cols) {
  const n = Math.min(128, Math.floor((packed.length * 8) / cols));
  paintTiles('#planeMosaic', n, (t, p) => {
    const i = t * cols + p;
    return ((packed[i >> 3] >> (i & 7)) & 1) ? 235 : 20;
  });
}
function drawWeightMosaic(W, cols) {
  const n = Math.min(128, Math.floor(W.length / cols));
  const maxAbs = new Float32Array(n);
  for (let t = 0; t < n; t++) for (let p = 0; p < cols; p++) maxAbs[t] = Math.max(maxAbs[t], Math.abs(W[t * cols + p]));
  paintTiles('#reconMosaic', n, (t, p) => 128 + 127 * (W[t * cols + p] / (maxAbs[t] || 1)));
}

// ── chart ────────────────────────────────────────────────────────────────────
const SVGNS = 'http://www.w3.org/2000/svg';
const el = (name, attrs = {}, text) => {
  const n = document.createElementNS(SVGNS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
};

function renderChart() {
  const svg = $('#chart');
  const W = svg.clientWidth || 640, H = svg.clientHeight || 300;
  const m = { l: 44, r: 40, t: 26, b: 36 };   // top room for digit labels at 100%
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const maxBytes = Math.max(110 * 1024, ...runs.map(r => r.totalBytes ?? r.bytes));
  const xMaxKB = niceCeil(maxBytes / 1024);
  const x = kb => m.l + (kb / xMaxKB) * (W - m.l - m.r);
  const y = a => m.t + (1 - a) * (H - m.t - m.b);

  // grid + axes (recessive)
  for (const a of [0, 0.25, 0.5, 0.75, 1]) {
    svg.append(el('line', { x1: m.l, x2: W - m.r, y1: y(a), y2: y(a), stroke: 'var(--grid)', 'stroke-width': 1 }));
    svg.append(el('text', { x: m.l - 8, y: y(a) + 4, 'text-anchor': 'end' }, `${a * 100}%`));
  }
  const step = niceStep(xMaxKB);
  for (let kb = 0; kb <= xMaxKB + 1e-9; kb += step) {
    svg.append(el('text', { x: x(kb), y: H - m.b + 16, 'text-anchor': 'middle' }, `${kb}`));
  }
  svg.append(el('text', { x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'axis-title' }, 'KB received'));

  // Before a run's first answer: a dashed line just above the axis, in the run's color.
  runs.forEach((run, i) => {
    const until = run.points.length ? run.points[0].bytes : (query ? run.wireBytes : 0);
    if (until <= 0) return;
    const yy = y(0) - 4 - 7 * i;
    svg.append(el('line', { x1: x(0), x2: x(until / 1024), y1: yy, y2: yy, stroke: `var(--series-${run.slot})`,
                            'stroke-width': 2, 'stroke-dasharray': '4 3', 'stroke-linecap': 'round' }));
    if (i === runs.length - 1) svg.append(el('text', { x: x(0) + 4, y: yy - 6 }, 'no answer yet'));
  });

  const endLabels = [];
  hoverTargets = [];
  // Draw the baseline last so its final marker (a ring) sits on top: both formats
  // end with the identical model, so their last points coincide.
  for (const run of [...runs].reverse()) {
    const color = `var(--series-${run.slot})`;
    if (run.points.length) {
      // step-after: confidence holds until the next refresh
      let d = '';
      run.points.forEach((p, i) => {
        const px = x(p.bytes / 1024), py = y(p.conf);
        d += i === 0 ? `M${px},${py}` : `H${px}V${py}`;
      });
      const last = run.points.at(-1);
      // hold the last value out to the bytes received so far (the whole model once done)
      const reach = run.doneAt != null && run.totalBytes ? run.totalBytes : run.bytes;
      if (reach > last.bytes) d += `H${x(reach / 1024)}`;
      svg.append(el('path', { d, fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
      run.points.forEach((p, i) => {
        const px = x(p.bytes / 1024), py = y(p.conf);
        // label above the point, unless the line drops into it from above (then below, clear of the line)
        const dropsIn = i > 0 && y(run.points[i - 1].conf) < py - 8;
        const g = el('g', { class: 'pt' });
        g.append(run.format === 'whole'
          ? el('circle', { cx: px, cy: py, r: 7, fill: 'none', stroke: color, 'stroke-width': 2.5 })
          : el('circle', { cx: px, cy: py, r: 4, fill: color, stroke: 'var(--surface-1)', 'stroke-width': 2 }));
        // the digit the model guessed at this point
        g.append(el('text', { x: px, y: dropsIn ? py + 19 : py - 11, 'text-anchor': 'middle', class: 'guess' }, `${p.digit}`));
        svg.append(g);
        hoverTargets.push({ run, p, px, py });
      });
      endLabels.push({ x: x(last.bytes / 1024) + 10, y: y(last.conf) + 4, text: run.short });
    }
  }
  // direct labels at line ends, nudged apart so they never overlap
  endLabels.sort((a, b) => a.y - b.y);
  endLabels.forEach((lab, i) => {
    for (let j = 0; j < i; j++) {
      const o = endLabels[j];
      if (Math.abs(o.x - lab.x) < 80 && Math.abs(o.y - lab.y) < 13) lab.y = o.y - 14;
    }
    svg.append(el('text', { x: lab.x, y: lab.y, 'font-weight': 600, style: 'fill: var(--text-secondary)' }, lab.text));
  });

  // One hover layer over the whole chart: it snaps to the nearest point, so every
  // point is reachable even when points are close together or on top of each other.
  hoverRing = el('circle', { r: 10, fill: 'none', stroke: 'var(--text-secondary)', 'stroke-width': 1.5,
                             visibility: 'hidden', 'pointer-events': 'none' });
  svg.append(hoverRing);
  const layer = el('rect', { x: 0, y: 0, width: W, height: H, fill: 'transparent' });
  layer.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect();
    hoverAt = { x: (e.clientX - r.left) * (W / r.width), y: (e.clientY - r.top) * (H / r.height) };
    updateHover();
  });
  layer.addEventListener('pointerleave', () => { hoverAt = null; updateHover(); });
  svg.append(layer);
  updateHover();   // the chart redraws while streaming; keep the tooltip where the pointer is
  renderLegend();
}

let hoverTargets = [], hoverRing = null, hoverAt = null;
const HOVER_RADIUS = 30;   // px: how far from a point the pointer may be and still pick it

function updateHover() {
  const tip = $('#tip');
  let best = null, bestD = HOVER_RADIUS;
  if (hoverAt) {
    for (const t of hoverTargets) {
      const d = Math.hypot(t.px - hoverAt.x, t.py - hoverAt.y);
      if (d < bestD) { best = t; bestD = d; }
    }
  }
  if (!best) { tip.hidden = true; hoverRing?.setAttribute('visibility', 'hidden'); return; }
  // every point at the same spot (both formats end with the identical model)
  const here = hoverTargets.filter(t => Math.hypot(t.px - best.px, t.py - best.py) < 3);
  hoverRing.setAttribute('cx', best.px); hoverRing.setAttribute('cy', best.py);
  hoverRing.setAttribute('visibility', 'visible');
  tip.innerHTML = here.map(({ run, p }) =>
    `<div class="tip-row"><span class="sw" style="background: var(--series-${run.slot})"></span><b>${run.name}</b><br>` +
    `${(p.bytes / 1024).toFixed(1)} KB · ${(p.t / 1000).toFixed(2)}s · ${p.bits} bit${p.bits === 1 ? '' : 's'}/weight<br>` +
    `guess <b>${p.digit}</b> · ${(p.conf * 100).toFixed(1)}% confident</div>`).join('');
  tip.hidden = false;
  const svg = $('#chart');
  const scale = svg.clientWidth / svg.viewBox.baseVal.width;
  // right of the point, or left of it when it would run off the edge
  let left = best.px * scale + 16;
  if (left + tip.offsetWidth > svg.clientWidth - 4) left = best.px * scale - 16 - tip.offsetWidth;
  tip.style.left = `${Math.max(0, left)}px`;
  tip.style.top = `${Math.max(0, best.py * scale - tip.offsetHeight / 2)}px`;
}

function renderLegend() {
  $('#legend').replaceChildren(...runs.map(r => {
    const s = document.createElement('span');
    s.className = 'item';
    s.innerHTML = `<span class="sw" style="background: var(--series-${r.slot})"></span>${r.name}`;
    return s;
  }));
}

function renderTable() {
  const fmt = (t, b) => (t == null ? '—' : `${(b / 1024).toFixed(1)} KB · ${(t / 1000).toFixed(2)}s`);
  $('#runs tbody').replaceChildren(...runs.map(r => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><span class="sw" style="background: var(--series-${r.slot})"></span>${r.name}</td>` +
      `<td>${r.firstAt ? fmt(r.firstAt.t, r.firstAt.bytes) : '—'}</td>` +
      `<td>${r.doneAt != null ? fmt(r.doneAt, r.bytes) : '—'}</td>` +
      `<td>${r.points.length ? `${r.points.at(-1).digit} · ${(r.points.at(-1).conf * 100).toFixed(0)}%` : '—'}</td>`;
    return tr;
  }));
}

function niceCeil(v) { const s = niceStep(v); return Math.ceil(v / s) * s; }
function niceStep(v) {
  const raw = v / 6, p = 10 ** Math.floor(Math.log10(raw)), n = raw / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
}

// ── drawing pad + MNIST-style preprocessing ──────────────────────────────────
const pad = $('#pad'), padCtx = pad.getContext('2d', { willReadFrequently: true });
// Clear wipes the drawing and every result (stopping any stream in progress);
// nothing comes back until Stream model is pressed.
function clearPad() {
  padCtx.fillStyle = '#000'; padCtx.fillRect(0, 0, pad.width, pad.height);
  $('#preview').getContext('2d').clearRect(0, 0, 28, 28);
  abort?.abort();
  query = null;
  runs = [];
  current = null;
  $('#status').textContent = '';
  renderChart(); renderTable(); renderPreds(null);
}
let drawing = false, last = null;
const padPoint = e => {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * (pad.width / r.width), (e.clientY - r.top) * (pad.height / r.height)];
};
pad.addEventListener('pointerdown', e => { drawing = true; last = padPoint(e); pad.setPointerCapture(e.pointerId); stroke(last); });
pad.addEventListener('pointermove', e => { if (drawing) { const p = padPoint(e); stroke(p); last = p; } });
const endStroke = () => { if (drawing) { drawing = false; drawPreview(); } };
pad.addEventListener('pointerup', endStroke);
pad.addEventListener('pointercancel', endStroke);
function stroke(p) {
  padCtx.strokeStyle = '#fff'; padCtx.lineWidth = 20; padCtx.lineCap = 'round'; padCtx.lineJoin = 'round';
  padCtx.beginPath(); padCtx.moveTo(...last); padCtx.lineTo(...p); padCtx.stroke();
}

// MNIST digits are scaled to fit a 20×20 box, then centered by center of mass in 28×28.
function padToInput() {
  const { width: w, height: h } = pad;
  const src = padCtx.getImageData(0, 0, w, h).data;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    if (src[(yy * w + xx) * 4] > 20) { x0 = Math.min(x0, xx); x1 = Math.max(x1, xx); y0 = Math.min(y0, yy); y1 = Math.max(y1, yy); }
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh);
  const box = new Float32Array(28 * 28);
  const offX = (28 - bw * s) / 2, offY = (28 - bh * s) / 2, SS = 4;
  for (let oy = 0; oy < 28; oy++) for (let ox = 0; ox < 28; ox++) {
    let acc = 0;
    for (let sy = 0; sy < SS; sy++) for (let sx = 0; sx < SS; sx++) {
      const sxp = Math.floor(x0 + (ox + (sx + 0.5) / SS - offX) / s);
      const syp = Math.floor(y0 + (oy + (sy + 0.5) / SS - offY) / s);
      if (sxp >= x0 && sxp <= x1 && syp >= y0 && syp <= y1) acc += src[(syp * w + sxp) * 4] / 255;
    }
    box[oy * 28 + ox] = acc / (SS * SS);
  }
  let mass = 0, cx = 0, cy = 0;
  for (let i = 0; i < 784; i++) { mass += box[i]; cx += box[i] * (i % 28); cy += box[i] * Math.floor(i / 28); }
  const dx = Math.round(13.5 - cx / mass), dy = Math.round(13.5 - cy / mass);
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    const nx = (i % 28) + dx, ny = Math.floor(i / 28) + dy;
    if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28) out[ny * 28 + nx] = box[i];
  }
  return out;
}

// After every stroke: show the 28×28 image the model will see. Results only
// change when Stream model is pressed.
function drawPreview() {
  const x = padToInput();
  const pctx = $('#preview').getContext('2d');
  pctx.clearRect(0, 0, 28, 28);
  if (!x) return;
  const img = pctx.createImageData(28, 28);
  x.forEach((v, i) => { img.data.set([v * 255, v * 255, v * 255, 255], i * 4); });
  pctx.putImageData(img, 0, 0);
}

function renderPreds(p) {
  const box = $('#preds');
  if (!p) { box.replaceChildren(); return; }
  const top = argmax(p);
  box.replaceChildren(...p.map((v, d) => {
    const row = document.createElement('div');
    row.className = `pred${d === top ? ' top' : ''}`;
    row.innerHTML = `<span>${d}</span><span class="bar"><span style="width:${(v * 100).toFixed(1)}%"></span></span>` +
                    `<span class="pct">${(v * 100).toFixed(0)}%</span>`;
    return row;
  }));
}

// ── wiring ───────────────────────────────────────────────────────────────────
$('#controls').addEventListener('submit', e => { e.preventDefault(); startRun(); });
$('#clearPad').addEventListener('click', clearPad);
window.addEventListener('resize', renderChart);

clearPad();
clearMosaic('#planeMosaic'); clearMosaic('#reconMosaic');
renderChart(); renderTable();
