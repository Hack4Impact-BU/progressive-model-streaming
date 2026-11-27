// Diffusion LLM tab: a chat box whose answers are written by a block diffusion model
// (SDAR-1.7B-Chat), shown step by step. Nothing to fill in here; the sampler is in sampler.js.
//
// The model (made by scripts/setup_llm.py) is served from /llm/ and run in the browser by
// onnxruntime-web (saved in /vendor/ort/): WebGPU when available, otherwise WebAssembly on
// the CPU (much slower). transformers.js (/vendor/transformers/) is used only for the
// tokenizer and chat template. The model starts loading as soon as the page opens. Each
// question replaces the previous one; no chat history is sent.

import { denoise } from './sampler.js';

const $ = sel => document.querySelector(sel);
const GEN_LENGTH = 256;        // most answers end well before this
const REPLAY_MS = 40;          // pause per step when replaying
// Reveal order inside each block; see sampler.js. 'random' makes the diffusion visible
// (words land all over the block); 'confidence' writes better answers but reads left to
// right. ?order=confidence in the URL overrides the default.
const ORDER = new URLSearchParams(location.search).get('order') ?? 'random';
const SUGGESTIONS = [
  'What is the capital of France?',
  'Explain photosynthesis to a child.',
  'Write a short poem about the ocean.',
];
const ICON_SEND = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const ICON_STOP = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"/></svg>';

let manifest = null;           // model/llm/manifest.json
let ort = null, session = null, tokenizer = null;
let stopIds = new Set();
let busy = false, stopRequested = false, pending = null;
let replayTimer = null;
const pieces = new Map();      // token id -> its text

// ── errors ───────────────────────────────────────────────────────────────────
function showError(err) {
  console.error(err);
  const box = $('#llmErrors');
  box.hidden = false;
  box.textContent = err?.message ?? String(err);
}
function clearError() { $('#llmErrors').hidden = true; }

// ── loading ──────────────────────────────────────────────────────────────────
async function hasWebGPU() {
  try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

// Download files into buffers, drawing one progress bar over all of them as bytes arrive.
async function download(urls) {
  const responses = await Promise.all(urls.map(async url => {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    return res;
  }));
  const sizes = responses.map(r => +r.headers.get('content-length'));
  const total = sizes.reduce((a, b) => a + b, 0);
  let got = 0;
  $('#llmProgress').hidden = false;
  return Promise.all(responses.map(async (res, i) => {
    const buf = new Uint8Array(sizes[i]);
    const reader = res.body.getReader();
    for (let at = 0; ;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf.set(value, at);
      at += value.length;
      got += value.length;
      drawProgress(got / total);
    }
    return buf;
  }));
}
function drawProgress(frac) {
  $('#llmProgress .bar > span').style.width = `${Math.min(100, 100 * frac)}%`;
}

async function load() {
  try {
    const res = await fetch('/llm/manifest.json');
    if (!res.ok) throw new Error();
    manifest = await res.json();
  } catch {
    $('#llmSetup').hidden = false;
    return;
  }
  let tf;
  try {
    [ort, tf] = await Promise.all([import('/vendor/ort/ort.webgpu.min.mjs'),
                                   import('/vendor/transformers/transformers.min.js')]);
  } catch {
    return showError('onnxruntime-web or transformers.js is missing from public/vendor/. Run scripts/setup_llm.py.');
  }
  ort.env.wasm.wasmPaths = '/vendor/ort/';
  // CPU fallback: more threads than the default of 4 (cross-origin isolation, set by server.js, allows it).
  ort.env.wasm.numThreads = Math.min(8, navigator.hardwareConcurrency || 4);
  ort.env.logLevel = 'error';
  tf.env.allowRemoteModels = false;
  tf.env.allowLocalModels = true;
  tf.env.localModelPath = '/llm/';
  tf.env.useBrowserCache = false;

  try {
    // The graph (<1 MB) and its weights (~1.6 GB) are separate files: onnxruntime-web can't
    // load a model this size from a single buffer.
    const base = `/llm/${manifest.dir}/`;
    const [[graph, weights], tok] = await Promise.all([
      download([base + manifest.file, base + manifest.dataFile]),
      tf.AutoTokenizer.from_pretrained(manifest.dir)]);
    tokenizer = tok;
    stopIds = new Set(manifest.stopIds);
    const attempts = (await hasWebGPU()) ? ['webgpu', 'wasm'] : ['wasm'];
    let lastErr;
    for (const ep of attempts) {
      try {
        session = await ort.InferenceSession.create(graph, {
          executionProviders: [ep],
          externalData: [{ path: manifest.dataFile, data: weights }],
          logSeverityLevel: 3,         // errors only: hides "some nodes run on CPU" (shape ops, by design)
          // Keep the block cache on the GPU between steps instead of copying it back each time.
          ...(ep === 'webgpu' ? { preferredOutputLocation: { present_k: 'gpu-buffer', present_v: 'gpu-buffer' } } : {}),
        });
        await warmUp();
        console.info(`Diffusion LLM: ${manifest.label} on ${ep}`);
        break;
      } catch (err) {
        console.warn(`${ep} failed`, err);
        lastErr = err;
        await session?.release?.();
        session = null;
      }
    }
    if (!session) throw lastErr;
  } catch (err) {
    showError(err);
  } finally {
    $('#llmProgress').hidden = true;
  }
  if (!session) return;
  setBusy(false);
  if (pending) { const q = pending; pending = null; send(q); }
}

// The model with its block cache: step() predicts the current block, commit() adds a
// finished block to the cache. One per answer.
function cachedModel() {
  const { layers, kvHeads, headDim } = manifest;
  const empty = () => new ort.Tensor('float16', new Uint16Array(0), [layers, kvHeads, 0, headDim]);
  let past = { k: empty(), v: empty() };
  const feeds = ids => ({
    input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
    past_k: past.k, past_v: past.v,
  });
  return {
    async step(ids) {
      const out = await session.run(feeds(ids), ['tokens', 'probs']);
      return { tokens: Int32Array.from(out.tokens.data, Number), probs: out.probs.data };
    },
    async commit(ids) {
      const out = await session.run(feeds(ids), ['present_k', 'present_v']);
      past.k.dispose?.(); past.v.dispose?.();
      past = { k: out.present_k, v: out.present_v };
    },
    dispose() { past.k.dispose?.(); past.v.dispose?.(); },
  };
}

async function warmUp() {
  const m = cachedModel();
  try {
    const ids = Int32Array.from([...promptIds('Hi'), manifest.maskId, manifest.maskId]);
    const { probs } = await m.step(ids);
    if (!probs.every(Number.isFinite)) throw new Error('model produced NaN');
  } finally {
    m.dispose();
  }
}

// ── prompts and tokens ───────────────────────────────────────────────────────
function promptIds(question) {
  const text = tokenizer.apply_chat_template([{ role: 'user', content: question }],
                                             { tokenize: false, add_generation_prompt: true });
  return tokenizer.encode(text, { add_special_tokens: false });
}

function piece(id) {
  let s = pieces.get(id);
  if (s === undefined) {
    s = tokenizer.decode([id], { skip_special_tokens: false, clean_up_tokenization_spaces: false });
    pieces.set(id, s);
  }
  return s;
}

// The visible answer ends at the first end-of-answer token.
function answerEnd(ids) {
  const end = ids.findIndex(id => stopIds.has(id));
  return end < 0 ? ids.length : end;
}

// ── rendering ────────────────────────────────────────────────────────────────
function renderSuggestions() {
  for (const s of SUGGESTIONS) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = s;
    b.addEventListener('click', () => {
      if (busy) return;
      if (session) send(s);
      else { pending = s; $('#llmInput').value = s; }   // sent as soon as the model is ready
    });
    $('#llmSuggestions').append(b);
  }
}

// Masked slots get slightly different widths so the gray reads as text-shaped.
const maskWidth = i => `${(1.3 + ((i * 7919) % 5) * 0.35).toFixed(2)}em`;

function renderTokens(el, snap) {
  const end = answerEnd(snap.ids);
  const fresh = new Set(snap.fresh);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < end; i++) {
    const span = document.createElement('span');
    if (snap.ids[i] === manifest.maskId) {
      span.className = 'tok masked';
      span.style.setProperty('--w', maskWidth(i));
    } else {
      span.className = fresh.has(i) ? 'tok fresh' : 'tok';
      span.textContent = piece(snap.ids[i]);
    }
    frag.append(span);
  }
  el.replaceChildren(frag);
}

function showReplay(el, snaps) {
  const total = snaps.at(-1).step;
  const box = el.querySelector('.replay');
  box.hidden = false;
  box.innerHTML = '<button type="button">Replay</button>' +
    `<input type="range" min="0" max="${snaps.length - 1}" value="${snaps.length - 1}" aria-label="Step">` +
    '<span class="mono small muted"></span>';
  const [btn, range, out] = box.children;
  const answer = el.querySelector('.answer');
  const show = k => {
    range.value = k;
    renderTokens(answer, snaps[k]);
    out.textContent = `step ${snaps[k].step} / ${total}`;
  };
  out.textContent = `${total} steps`;
  range.addEventListener('input', () => show(+range.value));
  btn.addEventListener('click', async () => {
    if (replayTimer) return;
    for (let k = 0; k < snaps.length; k++) {
      if (!el.isConnected) break;                 // replaced by a new question
      show(k);
      await new Promise(r => { replayTimer = setTimeout(r, REPLAY_MS); });
    }
    replayTimer = null;
  });
}

// ── asking ───────────────────────────────────────────────────────────────────
const nextFrame = () => new Promise(r => requestAnimationFrame(() => r()));

async function send(text) {
  text = text.trim();
  if (!text || busy || !session) return;
  clearError();
  $('#llmInput').value = '';
  clearTimeout(replayTimer);
  replayTimer = null;

  // A new question replaces the previous one.
  const user = document.createElement('div');
  user.className = 'msg user';
  user.textContent = text;
  const bot = document.createElement('div');
  bot.className = 'msg bot';
  bot.innerHTML = '<div class="answer"></div><div class="meta mono small"></div><div class="replay" hidden></div>';
  $('#llmThread').replaceChildren(user, bot);
  const answer = bot.querySelector('.answer'), meta = bot.querySelector('.meta');

  const snaps = [];
  const model = cachedModel();
  setBusy(true);
  try {
    const run = denoise({
      promptIds: promptIds(text), maskId: manifest.maskId, model,
      genLength: GEN_LENGTH, blockLength: manifest.blockLength, threshold: manifest.threshold,
      stopIds: manifest.stopIds, order: ORDER,
    });
    for await (const snap of run) {
      snaps.push(snap);
      renderTokens(answer, snap);
      meta.textContent = `step ${snap.step}`;     // the total isn't known until the answer ends
      if (stopRequested) break;
      await nextFrame();
    }
  } catch (err) {
    showError(err);
  } finally {
    model.dispose();
    setBusy(false);
  }
  meta.textContent = '';
  if (snaps.length > 1) showReplay(bot, snaps);
}

function setBusy(b) {
  busy = b;
  stopRequested = false;
  const ready = !!session;
  $('#llmInput').disabled = !ready;
  $('#llmSend').disabled = !ready;
  $('#llmSend').innerHTML = b ? ICON_STOP : ICON_SEND;
  $('#llmSend').setAttribute('aria-label', b ? 'Stop' : 'Send');
  for (const btn of document.querySelectorAll('#llmSuggestions button, #llmThread .replay button')) btn.disabled = b;
  if (ready && !b) $('#llmInput').focus({ preventScroll: true });
}

function wire() {
  $('#llmForm').addEventListener('submit', e => {
    e.preventDefault();
    if (busy) stopRequested = true;
    else send($('#llmInput').value);
  });
  $('#llmInput').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!busy) $('#llmForm').requestSubmit();     // Enter sends; only the button stops
    }
  });
}

wire();
renderSuggestions();
$('#llmSend').innerHTML = ICON_SEND;
load();
