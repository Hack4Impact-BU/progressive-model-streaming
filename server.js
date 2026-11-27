// Zero-dependency server for the progressive model streaming demo.
//
//   npm start                  → http://localhost:8000
//   PORT=9000 npm start        pick another port
//
// Routes
//   GET /                      the demo page (public/)
//   GET /model?format=...      streams the model as length-prefixed frames
//                              format = bitplanes (default) | whole
//   GET /llm/...               the diffusion LLM's files from model/llm/ (made by
//                              scripts/setup_llm.py), streamed with Content-Length
//
// Wire format: every frame is
//   [u32 payload length, little-endian][u8 kind][u8 layer][u8 plane][payload ...]
//   kind 0 = JSON header (shapes, per-row lo/scale, biases)
//   kind 1 = one packed bitplane of one layer (8 weights per byte, see bitplanes.js)
//   kind 2 = one whole 8-bit weight matrix, one byte per weight (baseline)
//
// Both formats carry exactly the same 8-bit model and the same number of bytes;
// only the order differs. The baseline sends each layer's weights in one piece,
// so nothing is usable until the end. Bitplanes are sent most-significant first,
// plane-major: plane 0 of every layer, then plane 1 of every layer, ..., so the
// browser can run the whole network after the first round.

import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { readFileSync, createReadStream } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { quantizeLayer, BITS } from './quantize.js';
import { accuracy, prepareTestSet } from './public/nn.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));

// Simulated slow network: 25 KB/s makes each bitplane take about half a second.
export const KB_PER_SEC = 25;
const SLICE = 1024;           // written 1 KB at a time, so frames really do arrive in pieces
const FRAME_HEADER = 7;

const model = JSON.parse(readFileSync(path.join(ROOT, 'model/weights.json'), 'utf8'));
const quantized = model.layers.map(l => quantizeLayer(l.W));

// Accuracy of the original float32 model on 500 test images (used by npm test).
const testSet = prepareTestSet(JSON.parse(readFileSync(path.join(ROOT, 'model/test500.json'), 'utf8')));
const referenceAccuracy = accuracy(model.layers.map(l => ({
  W: Float32Array.from(l.W.flat()), b: l.b, rows: l.W.length, cols: l.W[0].length,
})), testSet);

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
};

// Cross-origin isolation lets the diffusion tab's WebAssembly runtime use threads
// (SharedArrayBuffer). Everything the page loads is same-origin, so it costs nothing.
const ISOLATION = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export function frame(kind, layer, plane, payload) {
  const body = Buffer.from(payload.buffer
    ? new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength)
    : payload);
  const head = Buffer.alloc(FRAME_HEADER);
  head.writeUInt32LE(body.length, 0);
  head[4] = kind; head[5] = layer; head[6] = plane;
  return Buffer.concat([head, body]);
}

// Re-import bitplanes.js whenever it changes on disk, so edits take effect on
// the next request without restarting the server.
async function loadPackPlane() {
  const file = path.join(ROOT, 'bitplanes.js');
  const { mtimeMs } = await stat(file);
  return (await import(`${pathToFileURL(file).href}?v=${mtimeMs}`)).packPlane;
}

function buildFrames(format, packPlane) {
  const body = [];
  if (format === 'whole') {
    quantized.forEach((layer, L) => body.push(frame(2, L, 0, layer.q)));
  } else {
    for (let k = 0; k < BITS; k++) {              // plane 0 (MSB) ... plane 7 (LSB)
      quantized.forEach((layer, L) => {           // every layer gets plane k before plane k+1
        const packed = packPlane(layer.q, k);
        const expected = Math.ceil(layer.q.length / 8);
        if (!(packed instanceof Uint8Array) || packed.length !== expected) {
          throw new Error(`packPlane() returned ${packed?.constructor?.name ?? packed} of length ` +
                          `${packed?.length}, expected a Uint8Array of length ${expected}`);
        }
        body.push(frame(1, L, k, packed));
      });
    }
  }
  const header = {
    format, kbps: KB_PER_SEC, bits: BITS, referenceAccuracy,
    modelBytes: body.reduce((s, f) => s + f.length, 0),      // everything after the header frame
    layers: quantized.map((l, i) => ({
      rows: l.rows, cols: l.cols, lo: Array.from(l.lo), scale: Array.from(l.scale), b: model.layers[i].b,
    })),
  };
  return [frame(0, 0, 0, Buffer.from(JSON.stringify(header))), ...body];
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

// throttle = false streams as fast as possible (used by the tests).
export async function streamModel(res, format, throttle = true) {
  let frames;
  try {
    frames = buildFrames(format, format === 'bitplanes' ? await loadPackPlane() : null);
  } catch (err) {
    console.log(`  ✗ ${err.message}`);
    res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end(err.message);
    return;
  }
  res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store' });
  let closed = false;
  res.on('close', () => { closed = true; });
  const bytesPerMs = (KB_PER_SEC * 1024) / 1000;
  const t0 = Date.now();
  let sent = 0;
  for (const f of frames) {
    for (let i = 0; i < f.length && !closed; i += SLICE) {
      const piece = f.subarray(i, i + SLICE);
      res.write(piece);
      sent += piece.length;
      if (throttle) await sleep(piece.length / bytesPerMs);
    }
    if (closed) break;
  }
  res.end();
  console.log(`  ${closed ? '✗ client left after' : '✓ sent'} ${(sent / 1024).toFixed(1)} KB ` +
              `in ${((Date.now() - t0) / 1000).toFixed(1)}s  [${format}]`);
}

function notFound(res) {
  res.writeHead(404, { 'Content-Type': 'text/plain' });
  res.end('not found');
}

async function serveStatic(res, file) {
  try {
    const data = await readFile(file);
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] ?? 'application/octet-stream',
                         'Cache-Control': 'no-store' });
    res.end(data);
  } catch {
    notFound(res);
  }
}

// The LLM files are hundreds of MB, so stream them instead of reading them into
// memory. Content-Length lets the page draw a download progress bar.
async function serveLarge(req, res, file) {
  let info;
  try { info = await stat(file); } catch { return notFound(res); }
  if (!info.isFile()) return notFound(res);
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] ?? 'application/octet-stream',
                       'Content-Length': info.size, 'Cache-Control': 'no-cache' });
  if (req.method === 'HEAD') return res.end();
  const stream = createReadStream(file);
  stream.on('error', () => res.destroy());
  res.on('close', () => stream.destroy());
  stream.pipe(res);
}

// Resolve a URL path inside `dir`, or return null if it tries to escape it.
function inside(dir, rel) {
  const file = path.normalize(path.join(dir, rel));
  return file.startsWith(dir + path.sep) ? file : null;
}

export function createServer({ throttle = true } = {}) {
  const publicDir = path.join(ROOT, 'public');
  const llmDir = path.join(ROOT, 'model', 'llm');
  return http.createServer(async (req, res) => {
    for (const [k, v] of Object.entries(ISOLATION)) res.setHeader(k, v);
    const url = new URL(req.url, 'http://localhost');
    if (url.pathname === '/model') {
      const format = url.searchParams.get('format') === 'whole' ? 'whole' : 'bitplanes';
      console.log(`GET /model  format=${format}`);
      return streamModel(res, format, throttle);
    }
    let pathname;
    try { pathname = decodeURIComponent(url.pathname); } catch { res.writeHead(400); return res.end(); }
    if (pathname.startsWith('/llm/')) {
      const file = inside(llmDir, pathname.slice('/llm/'.length));
      if (!file) { res.writeHead(403); return res.end(); }
      return serveLarge(req, res, file);
    }
    const rel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
    const file = inside(publicDir, rel);
    if (!file) { res.writeHead(403); return res.end(); }
    return serveStatic(res, file);
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const port = Number(process.env.PORT) || 8000;
  createServer().listen(port, () => {
    console.log(`\nProgressive model streaming demo (${KB_PER_SEC} KB/s simulated network)`);
    console.log(`→ http://localhost:${port}\n`);
  });
}
