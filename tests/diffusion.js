// Tests for the Diffusion LLM tab: the block diffusion sampler (driven by a fake model, so
// no weights are needed) and the server's /llm/ route. Kept apart from tests/run.js so the
// workshop's "N of 11 pass" progression is unchanged; `npm test` runs this after it.

import { mkdirSync, writeFileSync, rmSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pickReveals, denoise } from '../public/diffusion/sampler.js';
import { createServer } from '../server.js';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
let passed = 0, failed = 0;
async function check(name, fn) {
  try { await fn(); passed++; console.log(`  ✓ ${name}`); }
  catch (err) { failed++; console.log(`  ✗ ${name}\n      ${err?.message ?? err}`); }
}
function eq(actual, expected, what) {
  const a = JSON.stringify(actual), e = JSON.stringify(expected);
  if (a !== e) throw new Error(`${what}\n expected ${e}\n      got ${a}`);
}

// A fake block model. In slot i of a block it predicts token 10 + i (or `stopAt`'s token in
// that slot), with confidence i / blockLength, so higher slots are revealed first. It records
// every call so the tests can check what the sampler sent and when.
const MASK = 0;
function fakeModel({ stopAt = null } = {}) {
  const calls = [];
  return {
    calls,
    async step(block) {
      calls.push({ kind: 'step', block: Array.from(block) });
      const tokens = Int32Array.from(block, (_, i) => 10 + i);
      if (stopAt && calls.filter(c => c.kind === 'step').length >= stopAt.afterSteps) tokens[stopAt.slot] = 99;
      return { tokens, probs: Float32Array.from(block, (_, i) => i / block.length) };
    },
    async commit(block) { calls.push({ kind: 'commit', block: Array.from(block) }); },
  };
}
async function collect(opts) {
  const snaps = [];
  for await (const s of denoise({ maskId: MASK, blockLength: 8, threshold: 0.7, ...opts })) snaps.push(s);
  return snaps;
}

console.log('\nDiffusion sampler (public/diffusion/sampler.js)');
await check('pickReveals keeps every masked slot at or above the threshold', () => {
  const block = [MASK, 5, MASK, MASK];
  eq(pickReveals(block, [1, 2, 3, 4], [0.9, 0.99, 0.2, 0.7], MASK, 0.7), [0, 3], 'reveals');
});
await check('pickReveals falls back to the single most confident slot, and to none when nothing is masked', () => {
  eq(pickReveals([MASK, MASK, MASK], [1, 2, 3], [0.1, 0.5, 0.3], MASK, 0.7), [1], 'fallback');
  eq(pickReveals([4, 5], [1, 2], [0.9, 0.9], MASK, 0.7), [], 'nothing masked');
});
await check('denoise aligns blocks to the sequence start, prefills whole prompt blocks and fills every slot', async () => {
  const prompt = Array.from({ length: 11 }, (_, i) => 100 + i);   // 11 tokens: one whole block + 3 in the next
  const model = fakeModel();
  const snaps = await collect({ promptIds: prompt, genLength: 13, model });   // 24 tokens = 3 blocks of 8
  eq(model.calls[0], { kind: 'commit', block: prompt.slice(0, 8) }, 'first call: the whole prompt block goes to the cache');
  eq(model.calls[1].block.slice(0, 3), prompt.slice(8), 'the first answer block starts with the rest of the prompt');
  eq(Array.from(snaps[0].ids), Array(13).fill(MASK), 'first snapshot is all masks');
  const last = Array.from(snaps.at(-1).ids);
  eq(last, last.map((_, j) => 10 + ((j + 11) % 8)), "final tokens are the model's predictions for their slots");
  eq(model.calls.filter(c => c.kind === 'commit').length, 2, 'commits: the prompt block and the middle block (the last needs none)');
});
await check('denoise finishes one block before starting the next, most confident slots first', async () => {
  const snaps = await collect({ promptIds: [1], genLength: 15, model: fakeModel() });
  const order = snaps.slice(1).map(s => s.fresh);
  // Slot confidences are i/8. Block 1 holds the prompt token plus answer positions 0-6: slots 6-7
  // (0.75, 0.875) clear the 0.7 threshold together, then the rest go one at a time, highest
  // first. Block 2 (answer positions 7-14) then opens with its own slots 6-7.
  eq(order.slice(0, 7), [[5, 6], [4], [3], [2], [1], [0], [13, 14]], 'positions revealed per step');
});
await check("order 'random' reveals one slot per step, scattered, and still finishes each block first", async () => {
  let seed = 7;
  const random = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);   // reproducible
  const snaps = await collect({ promptIds: [1], genLength: 15, model: fakeModel(), order: 'random', random });
  const order = snaps.slice(1).flatMap(s => s.fresh);
  eq(snaps.slice(1).map(s => s.fresh.length), Array(15).fill(1), 'one token per step');
  eq([...order].sort((a, b) => a - b), [...Array(15).keys()], 'every answer position revealed once');
  if (order.slice(0, 7).some(p => p >= 7)) throw new Error(`block 2 started before block 1 was full: ${order}`);
  const ascending = order.slice(0, 7).every((p, i, a) => i === 0 || a[i - 1] < p);
  const descending = order.slice(0, 7).every((p, i, a) => i === 0 || a[i - 1] > p);
  if (ascending || descending) throw new Error(`expected a scattered order, got ${order.slice(0, 7)}`);
});
await check('denoise stops after the block where the end-of-answer token appears', async () => {
  const model = fakeModel({ stopAt: { afterSteps: 1, slot: 7 } });
  const snaps = await collect({ promptIds: [1], genLength: 23, model, stopIds: [99] });
  if (!Array.from(snaps.at(-1).ids).includes(99)) throw new Error('stop token never appeared');
  if (model.calls.some(c => c.kind === 'commit')) throw new Error('committed a block after the answer ended');
  if (model.calls.some(c => c.block[0] !== 1)) throw new Error('stepped a block after the one that ended the answer');
});

console.log('\nServer /llm/ route');
await check('serves model files with Content-Length, 404s missing ones, 403s escapes', async () => {
  const dir = path.join(ROOT, 'model', 'llm');
  const made = !existsSync(dir);
  const probe = path.join(dir, '__test_probe.json');
  mkdirSync(dir, { recursive: true });
  writeFileSync(probe, '{"ok":true}');
  const server = createServer({ throttle: false }).listen(0);
  await new Promise(r => server.once('listening', r));
  const base = `http://localhost:${server.address().port}`;
  try {
    const ok = await fetch(`${base}/llm/__test_probe.json`);
    eq(ok.status, 200, 'status of an existing file');
    eq(ok.headers.get('content-length'), '11', 'Content-Length');
    eq(await ok.text(), '{"ok":true}', 'body');
    eq(ok.headers.get('cross-origin-embedder-policy'), 'require-corp', 'COEP header');
    eq((await fetch(`${base}/llm/nope.onnx`)).status, 404, 'status of a missing file');
    eq((await fetch(`${base}/llm/..%2F..%2Fserver.js`)).status, 403, 'status of a path escaping model/llm');
    eq((await fetch(`${base}/`)).headers.get('cross-origin-opener-policy'), 'same-origin', 'COOP header on the page');
  } finally {
    server.close();
    rmSync(made ? dir : probe, { recursive: true, force: true });
  }
});

console.log(`\n${passed} passed, ${failed} failed (diffusion tab)\n`);
process.exit(failed ? 1 : 0);
