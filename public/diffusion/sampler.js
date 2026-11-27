// Block diffusion text generation, the way SDAR does it.
//
// The answer starts as [MASK] tokens. It is written one block of 32 tokens at a time, left
// to right, but *inside* a block there is no order: every step runs the model once on the
// current block, which predicts a token for every masked slot at the same time, and we keep
// some of those predictions; the rest stay masked for the next step. Which ones (`order`):
//   'confidence'  every prediction the model is at least `threshold` sure of (at least one).
//                 SDAR's default: best answers, fewest steps, but the confident slots are
//                 nearly always the next few words, so it reads left to right.
//   'random'      one masked slot chosen at random per step. Rougher answers and one step per
//                 token, but the block visibly fills in all over at once.
// When a block has no masks left it is "committed": run once more so its keys and values
// join the cache that later blocks attend to.
//
// Blocks are aligned to the start of the whole sequence (prompt included), as in training:
// whole prompt blocks go straight into the cache, and the first answer block shares its
// first few slots with the end of the prompt.
//
// No DOM and no model here: the caller passes `model`, so tests can drive it with a fake.
//   model.step(blockIds)   -> Promise<{ tokens, probs }>  top token and its probability per slot
//   model.commit(blockIds) -> Promise<void>               add the finished block to the cache

// Positions (indexes into `block`) to reveal this step.
export function pickReveals(block, tokens, probs, maskId, threshold, order = 'confidence', random = Math.random) {
  const masked = [];
  for (let i = 0; i < block.length; i++) if (block[i] === maskId) masked.push(i);
  if (order === 'random') return masked.length ? [masked[Math.floor(random() * masked.length)]] : [];
  const sure = masked.filter(i => probs[i] >= threshold);
  if (sure.length) return sure;
  let best = masked[0];
  for (const i of masked) if (probs[i] > probs[best]) best = i;
  return masked.length ? [best] : [];
}

// Yields one snapshot per step, plus a first one with everything masked:
//   { step, ids, fresh }
//     ids    Int32Array of the answer (genLength tokens), maskId where still masked
//     fresh  positions in `ids` revealed by this step
// Stops after the block in which a stop token (end of answer) appears, or after genLength.
export async function* denoise({ promptIds, maskId, model, genLength = 128, blockLength = 32,
                                 threshold = 0.7, stopIds = [], order = 'confidence', random = Math.random }) {
  if (order !== 'confidence' && order !== 'random') throw new Error(`unknown order '${order}'`);
  const n0 = promptIds.length;
  const total = Math.ceil((n0 + genLength) / blockLength) * blockLength;
  const x = new Int32Array(total).fill(maskId);
  x.set(promptIds);
  const answer = () => x.slice(n0, n0 + genLength);
  const stops = new Set(stopIds);

  let step = 0;
  yield { step, ids: answer(), fresh: [] };

  const first = Math.floor(n0 / blockLength);
  for (let b = 0; b < first; b++) await model.commit(x.subarray(b * blockLength, (b + 1) * blockLength));

  for (let lo = first * blockLength; lo < total; lo += blockLength) {
    const block = x.subarray(lo, lo + blockLength);           // a view: writes land in x
    while (block.includes(maskId)) {
      const { tokens, probs } = await model.step(block);
      const reveal = pickReveals(block, tokens, probs, maskId, threshold, order, random);
      for (const i of reveal) block[i] = tokens[i];
      step++;
      yield { step, ids: answer(), fresh: reveal.map(i => lo + i - n0).filter(p => p >= 0 && p < genLength) };
    }
    for (let i = Math.max(lo, n0); i < lo + blockLength; i++) if (stops.has(x[i])) return;   // answer ended
    if (lo + blockLength < total) await model.commit(block);
  }
}
