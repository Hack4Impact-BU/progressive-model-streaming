"""One-time setup for the Diffusion LLM tab (optional; the workshop itself doesn't need it).

    python3 -m venv .venv && .venv/bin/pip install torch transformers onnx onnxruntime onnx_ir
    .venv/bin/python scripts/setup_llm.py

What it does (~5 minutes; downloads ~4 GB, writes ~1.6 GB):
  1. Downloads JetLM/SDAR-1.7B-Chat-b32 from Hugging Face (Apache-2.0). SDAR is a block
     diffusion chat model built on Qwen3-1.7B: it writes the answer 32 tokens at a time,
     filling each block's [MASK] slots in whatever order it is most sure of.
  2. Rebuilds it with scripts/sdar_model.py (our own ~100-line copy of the architecture, so
     no code from the model repo runs), exports it to ONNX in fp16, and quantizes the weight
     matrices to 4 bits: model/llm/SDAR-1.7B-Chat/model_q4f16.onnx (the graph, <1 MB) and
     model_q4f16.onnx_data (the weights, ~1.6 GB). Keeping the weights in a separate file is
     what lets onnxruntime-web load a model this size; inline, it runs out of address space.
  3. Copies the tokenizer, with the chat template inlined (transformers.js reads it from
     tokenizer_config.json), and writes model/llm/manifest.json.
  4. Saves onnxruntime-web (runs the model) and transformers.js (tokenizer only) into
     public/vendor/, so the page works offline.
  5. Generates one answer with the exported model as a smoke test.

After this, `npm start` alone serves everything. Re-running is safe; it overwrites.
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLM_DIR = ROOT / "model" / "llm"
VENDOR_DIR = ROOT / "public" / "vendor"
sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = "JetLM/SDAR-1.7B-Chat-b32"
MODEL_DIR_NAME = "SDAR-1.7B-Chat"
BLOCK = 32                       # the block length this checkpoint was trained with ("-b32")
THRESHOLD = 0.7                  # reveal every masked slot the model is at least this sure of
STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]

VENDOR = {
    "transformers": ("@huggingface/transformers", "3.8.1", ["transformers.min.js"]),
    "ort": ("onnxruntime-web", "1.27.0", [
        "ort.webgpu.min.mjs",
        "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm",
        "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm",
        "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
    ]),
}


def need(*modules):
    for m in modules:
        try:
            __import__(m)
        except ImportError:
            sys.exit(f"Missing Python package '{m}'. Install with:\n"
                     "  pip install torch transformers onnx onnxruntime onnx_ir")


def export_fp16(snapshot, out):
    import torch
    from sdar_model import load
    print("Exporting to ONNX (fp16) ...")
    model, cfg = load(snapshot, dtype=torch.float16)
    L, kvh, d = cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg["head_dim"]
    ids = torch.zeros((1, BLOCK), dtype=torch.int64)
    past = torch.zeros(L, kvh, BLOCK, d, dtype=torch.float16)
    torch.onnx.export(
        model, (ids, past, past.clone()), str(out), dynamo=False, opset_version=17,
        input_names=["input_ids", "past_k", "past_v"],
        output_names=["tokens", "probs", "present_k", "present_v"],
        dynamic_axes={"input_ids": {1: "n"}, "past_k": {2: "P"}, "past_v": {2: "P"},
                      "tokens": {0: "n"}, "probs": {0: "n"}, "present_k": {2: "T"}, "present_v": {2: "T"}},
        external_data=True)
    return cfg


def quantize_q4(src, dst):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (DefaultWeightOnlyQuantConfig,
                                                                  MatMulNBitsQuantizer)
    print("Quantizing weight matrices to 4 bits ...")
    q = MatMulNBitsQuantizer(onnx.load(str(src)),
                             algo_config=DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True,
                                                                      accuracy_level=4))
    q.process()
    data = dst.with_name(dst.name + "_data")
    data.unlink(missing_ok=True)             # onnx appends to an existing data file
    onnx.save(q.model.model, str(dst), save_as_external_data=True, all_tensors_to_one_file=True,
              location=data.name, size_threshold=1024)
    return data


def copy_tokenizer(snapshot, dst):
    shutil.copy(snapshot / "tokenizer.json", dst / "tokenizer.json")
    cfg = json.loads((snapshot / "tokenizer_config.json").read_text())
    template = snapshot / "chat_template.jinja"
    if "chat_template" not in cfg and template.exists():
        cfg["chat_template"] = template.read_text()
    (dst / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2))


def vendor():
    for sub, (pkg, version, files) in VENDOR.items():
        d = VENDOR_DIR / sub
        d.mkdir(parents=True, exist_ok=True)
        for name in files:
            url = f"https://cdn.jsdelivr.net/npm/{pkg}@{version}/dist/{name}"
            print(f"Downloading {url}")
            with urllib.request.urlopen(url) as r, open(d / name, "wb") as f:
                shutil.copyfileobj(r, f)
        (d / "VERSION").write_text(f"{pkg} {version}\n")


def generate(run, prompt, mask_id, stop_ids, gen_length=128):
    """Block diffusion with a cache, threshold remasking, greedy. A Python copy of
    public/diffusion/sampler.js, used for the smoke test. Returns (answer ids, steps)."""
    import numpy as np
    n0 = len(prompt)
    total = -(-(n0 + gen_length) // BLOCK) * BLOCK     # blocks are aligned to the start of the sequence
    x = np.full(total, mask_id, dtype=np.int64)
    x[:n0] = prompt
    steps = 0
    for b in range(n0 // BLOCK):                         # whole prompt blocks go straight into the cache
        run(x[b * BLOCK:(b + 1) * BLOCK], commit=True)
    for lo in range((n0 // BLOCK) * BLOCK, total, BLOCK):
        blk = x[lo:lo + BLOCK]
        while (blk == mask_id).any():
            tokens, probs = run(blk)
            steps += 1
            masked = np.where(blk == mask_id)[0]
            pick = masked[probs[masked] >= THRESHOLD]
            if len(pick) == 0:
                pick = masked[[int(np.argmax(probs[masked]))]]
            blk[pick] = tokens[pick]
        run(blk, commit=True)
        if any(int(t) in stop_ids for t in blk[max(0, n0 - lo):]):
            break
    ans = [int(t) for t in x[n0:]]
    return ans[:next((i for i, t in enumerate(ans) if t in stop_ids), len(ans))], steps


def smoke_test(model_path, tokenizer, cfg, mask_id, stop_ids):
    import numpy as np
    import onnxruntime as ort
    print(f"\nSmoke test: {model_path.name} on CPU")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    L, kvh, d = cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg["head_dim"]
    cache = {"k": np.zeros((L, kvh, 0, d), np.float16), "v": np.zeros((L, kvh, 0, d), np.float16)}

    def run(ids, commit=False):
        out = sess.run(None, {"input_ids": np.asarray(ids, np.int64)[None],
                              "past_k": cache["k"], "past_v": cache["v"]})
        if commit:
            cache["k"], cache["v"] = out[2], out[3]
        return out[0], out[1]

    q = "Why is the sky blue?"
    text = tokenizer.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    t = time.time()
    ans, steps = generate(run, tokenizer(text, add_special_tokens=False)["input_ids"], mask_id, stop_ids)
    print(f"  Q: {q}\n  A: {tokenizer.decode(ans).strip()}\n  ({len(ans)} tokens in {steps} steps, {time.time() - t:.1f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-vendor", action="store_true", help="don't re-download onnxruntime-web/transformers.js")
    ap.add_argument("--skip-smoke-test", action="store_true")
    args = ap.parse_args()

    need("torch", "transformers", "onnx", "onnxruntime", "onnx_ir", "safetensors")
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    print(f"Downloading {REPO} ...")
    snapshot = Path(snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))
    model_dir = LLM_DIR / MODEL_DIR_NAME
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model_q4f16.onnx"

    with tempfile.TemporaryDirectory() as tmp:
        fp16 = Path(tmp) / "model_fp16.onnx"
        cfg = export_fp16(snapshot, fp16)
        data_path = quantize_q4(fp16, model_path)
    copy_tokenizer(snapshot, model_dir)

    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    mask_id = tokenizer.mask_token_id
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS]
    manifest = {
        "dir": MODEL_DIR_NAME, "file": model_path.name, "dataFile": data_path.name,
        "label": "SDAR-1.7B-Chat", "params": "1.7B", "source": REPO, "license": "Apache-2.0",
        "sizeMB": round((model_path.stat().st_size + data_path.stat().st_size) / 1e6),
        "maskId": mask_id, "stopIds": stop_ids, "blockLength": BLOCK, "threshold": THRESHOLD,
        "layers": cfg["num_hidden_layers"], "kvHeads": cfg["num_key_value_heads"], "headDim": cfg["head_dim"],
    }
    (LLM_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {model_path.relative_to(ROOT)} + {data_path.name} ({manifest['sizeMB']} MB)")

    if not args.skip_vendor:
        vendor()
    if not args.skip_smoke_test:
        smoke_test(model_path, tokenizer, cfg, mask_id, set(stop_ids))
    print("\nDone. Run `npm start` and open http://localhost:8000/#diffusion")


if __name__ == "__main__":
    main()
