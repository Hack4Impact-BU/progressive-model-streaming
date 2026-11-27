// npm test: checks the four workshop functions one at a time, then streams the
// real model end to end through a local server.

import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { packPlane } from '../bitplanes.js';
import { streamModel, parseFrames, applyPlane, dequantize } from '../public/decode.js';
import { accuracy, prepareTestSet } from '../public/nn.js';
import { createServer, frame } from '../server.js';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
let passed = 0, failed = 0;

async function check(name, fn) {
  try {
    await fn();
    passed++;
    console.log(`  ✓ ${name}`);
  } catch (err) {
    failed++;
    console.log(`  ✗ ${name}\n      ${String(err?.message ?? err).split('\n').join('\n      ')}`);
  }
}
function eq(actual, expected, what) {
  const a = JSON.stringify(Array.from(actual ?? [])), e = JSON.stringify(Array.from(expected));
  if (a !== e) throw new Error(`${what}\n expected ${e}\n      got ${a}`);
}

// 1003 pseudo-random 8-bit weights (seeded, so they're the same every run) and their 8
// bitplanes, packed as packPlane should pack them: PLANES[k] is plane k, base64-encoded.
// The planes were computed once and stored, so the tests don't contain an answer.
let seed = 42;
const rand = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
const Q = Uint8Array.from({ length: 1003 }, () => Math.floor(rand() * 256));
const PLANES = [
  'fzhOJ+tXQX4sMFIPurNDU19YcwNBlc7xB98gYTpoaHUnEtxz3dTzV2GAQ7K1rGHpF+hZ2JnHw9kl3gAgtf9h8dj1/dcpDeHn3wiwpn1qnNZMEptEetEKK9GGi4JOIG7rdp14lCiPX+Pw+2+OBTCEAArMaC05kDrNJliRm5QH',
  'FMx+lwZ2SxGt6HU0ndDWYCOMJkNTcbGTt0QBoFWExpHEqNHUjjAAVtdvW1+RbG7Snvv9o7XzFfvipzUj/+NrZPj24mcd5yXFMLfiegMycdQLoH2FduZdvzVGDulTM1bLv7IRFo3b26/6uC3TpCnYg6Jh4ox5MOs9BrUuBVIB',
  'rDoSIoDp6ATc5KZ5iGBZYaN5w/YITB+TsBm2V2/wvFUG5Q1Xx1ad/0KkpioPqjgsPxLJe4TFi0u6LvaUiyj0nGoEWlqpth41gNn6EKtfMqpMgqed8XXcW6NNKEmIMbqk+Aam0i1ZGoO+nAa+S4OwtUNcS4Gy5y5CEiFMoTEH',
  'KVpdGiAfie96KUFQ+V+2ba1vidJYL0ZIh8Zg4BBkyV6f09tpnAjsRYGBZNKjdQ+fjHWMEVs7/eEhnB+9DIEBrISTTmyfvegI7NrXQDi6IXgY4K/nRzWyvu0wZQq7+mkqkMk0aOhQvkcJspUpSCCj214xcNsD75tno2lJm/kH',
  'BG+FTEBqy3bYeKVxbi4CEI6pkLwkgf0lzBuX5WI3XdrgZuprM9HDc3G/6FAGM+WIbvAwQrfc6tXas6GPg4T0McMSBqMFm8Uq8Z8sNKBDBazl0bNPaSAud25oGCJqMg3co/iXvul9ZcRuR6a0cjATQ+2W5p3wOYFkSBJO4+YD',
  'w1lq/84w/NqXZmhTidXXiX4O4bAVkSGmPi85VQI4IuJH5uU0sjrjNFoautJWw2aZSGiEeVOXH1+qcvYmBxjO1shU2cRjjN40WWtbTvNWuRtMXZ2rDntU4P+AMsLjtZBY+haeZjMVMp5KTSV5Lnm/s+yL2etGgG/8RsY/X0QG',
  'jCj7duDLcvUEO6WnFuTE6ptyEnW+F+h5IXRVQTKlRm4Amxox+gvG+Onet4ojYsoKGYfKtr5Bv8nZdvkhTTUvH45Mk3XepmwRTztQDtcYTAZWX4dMs8uduIO9vSgee8qyjVOgMxyeHq9dqOpNkv6HIlDAxCfOturTQ3wVtIEG',
  'Q770CCWx6C8YjJoGQOXy3arqlcV7fTuUxgfS05e7FpNMWo755V62X5ICs/4phGs0Jg6v2fGSaCYEi62goVdwAX+iA7CTbVgugEWcI7cKaWAWhGYHl1Ks/fPhYoZtB3JJ2fzvQaeNWv5gZV5DAyaepNYwd+HNIjJRnspTH+MF',
].map(b64 => new Uint8Array(Buffer.from(b64, 'base64')));

console.log('\n1  packPlane (bitplanes.js)');
await check('worked example from the comments', () => {
  eq(packPlane(Uint8Array.from([0b10000000, 0, 0b11111111]), 0), [0b101], 'packPlane([128,0,255], 0)');
});
await check('every plane of random weights (length not a multiple of 8)', () => {
  for (let k = 0; k < 8; k++) eq(packPlane(Q, k), PLANES[k], `plane ${k}`);
});

console.log('\n2  parseFrames (public/decode.js)');
const frames = [frame(0, 0, 0, Buffer.from('{"hi":1}')), frame(1, 0, 3, Uint8Array.from([1, 2, 3])),
                frame(1, 1, 3, new Uint8Array(0)), frame(2, 1, 0, Uint8Array.from([9, 8, 7, 6, 5]))];
const stream = new Uint8Array(Buffer.concat(frames));
const expectFrames = [[0, 0, 0, [...Buffer.from('{"hi":1}')]], [1, 0, 3, [1, 2, 3]], [1, 1, 3, []], [2, 1, 0, [9, 8, 7, 6, 5]]];
function feed(chunks) {
  const got = [];
  let buf = new Uint8Array(0);
  for (const c of chunks) {
    const merged = new Uint8Array(buf.length + c.length);
    merged.set(buf); merged.set(c, buf.length);
    buf = parseFrames(merged, (kind, layer, plane, payload) => got.push([kind, layer, plane, Array.from(payload)]));
    if (!(buf instanceof Uint8Array)) throw new Error(`parseFrames must return the leftover bytes (a Uint8Array), got ${buf}`);
  }
  return { got, left: buf };
}
await check('all frames in one chunk', () => {
  const { got, left } = feed([stream]);
  if (JSON.stringify(got) !== JSON.stringify(expectFrames)) throw new Error(`got frames ${JSON.stringify(got)}`);
  if (left.length) throw new Error(`expected no leftover bytes, got ${left.length}`);
});
await check('one byte at a time (frames split across chunks)', () => {
  const { got, left } = feed([...stream].map(b => Uint8Array.of(b)));
  if (JSON.stringify(got) !== JSON.stringify(expectFrames)) throw new Error(`got frames ${JSON.stringify(got)}`);
  if (left.length) throw new Error(`expected no leftover bytes, got ${left.length}`);
});
await check('incomplete tail is returned, not dropped', () => {
  const { got, left } = feed([stream.subarray(0, stream.length - 2)]);
  if (got.length !== 3) throw new Error(`expected 3 complete frames, got ${got.length}`);
  if (left.length !== 7 + 5 - 2) throw new Error(`expected 10 leftover bytes, got ${left.length}`);
});

console.log('\n3  applyPlane (public/decode.js)');
await check('rebuilds q exactly from all 8 planes (any order)', () => {
  const acc = new Uint8Array(Q.length);
  for (const k of [3, 0, 7, 1, 6, 2, 5, 4]) applyPlane(acc, PLANES[k].slice(), k);
  eq(acc, Q, 'qAcc after all planes');
});
await check('after planes 0 and 1, only the top 2 bits are set', () => {
  const q = Q.slice(0, 64), acc = new Uint8Array(64);              // the first 64 weights = first 8 bytes of each plane
  applyPlane(acc, PLANES[0].slice(0, 8), 0); applyPlane(acc, PLANES[1].slice(0, 8), 1);
  eq(acc, q.map(v => v & 0b11000000), 'qAcc after planes 0,1');
});

console.log('\n4  dequantize (public/decode.js)');
const layer = { rows: 2, cols: 2, lo: Float64Array.of(-1, 0), scale: Float64Array.of(0.5, 2),
                qAcc: Uint8Array.of(0b10000000, 0, 0b11000000, 0b01000000) };
const close = (got, want, what) => {
  if (!(got instanceof Float32Array)) throw new Error(`${what}: expected a Float32Array, got ${got?.constructor?.name ?? got}`);
  want.forEach((w, i) => { if (Math.abs(got[i] - w) > 1e-3) throw new Error(`${what}: index ${i} expected ${w}, got ${got[i]}`); });
};
await check('2 planes known: missing 6 bits filled with their expected value (+31.5)', () => {
  close(dequantize(layer, 0b11000000), [-1 + 0.5 * 159.5, -1 + 0.5 * 31.5, 2 * 223.5, 2 * 95.5], 'knownMask=0b11000000');
});
await check('all 8 planes known: no fill, exact dequantization', () => {
  close(dequantize(layer, 0xff), [-1 + 0.5 * 128, -1, 2 * 192, 2 * 64], 'knownMask=0xff');
});

console.log('\nEnd to end: stream the real model through a local server');
await check('stream reconstructs the model; accuracy climbs plane by plane', async () => {
  const server = createServer({ throttle: false }).listen(0);
  await new Promise(r => server.once('listening', r));
  const test = prepareTestSet(JSON.parse(readFileSync(path.join(ROOT, 'model/test500.json'), 'utf8')));
  let layers = null, header = null;
  const curve = [];
  try {
    await streamModel(`http://localhost:${server.address().port}/model`, (kind, L, k, payload) => {
      if (kind === 0) {
        header = JSON.parse(new TextDecoder().decode(payload));
        layers = header.layers.map(l => ({ ...l, qAcc: new Uint8Array(l.rows * l.cols), known: 0 }));
        return;
      }
      applyPlane(layers[L].qAcc, payload, k);
      layers[L].known |= 0x80 >> k;
      if (L === layers.length - 1) {
        const model = layers.map(l => ({ W: dequantize(l, l.known), b: l.b, rows: l.rows, cols: l.cols }));
        curve.push(accuracy(model, test));
      }
    });
  } finally { server.close(); }
  console.log(`      accuracy after each plane: ${curve.map(a => (a * 100).toFixed(1) + '%').join('  ')}`);
  console.log(`      full precision:            ${(header.referenceAccuracy * 100).toFixed(1)}%`);
  if (curve.length !== 8) throw new Error(`expected 8 refreshes, got ${curve.length}`);
  if (Math.abs(curve[7] - header.referenceAccuracy) > 0.01) throw new Error('final accuracy should match full precision within 1%');
});

await check('baseline and bitplanes carry the same 8-bit model in the same number of bytes', async () => {
  const server = createServer({ throttle: false }).listen(0);
  await new Promise(r => server.once('listening', r));
  const receive = async format => {
    let layers = null, bytes = 0;
    await streamModel(`http://localhost:${server.address().port}/model?format=${format}`, (kind, L, k, payload) => {
      bytes += 7 + payload.length;
      if (kind === 0) {
        layers = JSON.parse(new TextDecoder().decode(payload)).layers.map(l => new Uint8Array(l.rows * l.cols));
      } else if (kind === 1) applyPlane(layers[L], payload, k);
      else if (kind === 2) layers[L].set(payload);
    });
    return { layers, bytes };
  };
  try {
    const whole = await receive('whole'), planes = await receive('bitplanes');
    whole.layers.forEach((q, L) => eq(planes.layers[L], q, `layer ${L + 1} weights`));
    console.log(`      bytes: baseline ${whole.bytes}, bitplanes ${planes.bytes} ` +
                `(+${planes.bytes - whole.bytes}: 7-byte headers on the 14 extra frames, plus the longer format name)`);
    if (Math.abs(planes.bytes - whole.bytes) > 200) throw new Error('byte counts should differ only by frame headers');
  } finally { server.close(); }
});

console.log(`\n${passed} passed, ${failed} failed\n`);
process.exit(failed ? 1 : 0);
