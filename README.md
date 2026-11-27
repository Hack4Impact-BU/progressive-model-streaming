# Progressive model streaming

Models are files, and big files are slow to download. A progressive JPEG fixes this for images: it sends a blurry version of the whole picture first, then sharpens it. In this workshop you'll do the same for a neural network. The server sends a small digit classifier **one bitplane at a time, most significant bit first**, and the browser starts making predictions after the first 1/8 of the download, getting more accurate as each plane arrives. All you need is Node.js 18 or newer; there's nothing to install.

```bash
npm start    # the demo, at http://localhost:8000
npm test     # checks your four functions
```

Your job is to write four short functions; everything else is already built. Each one has a full spec, an example and hints in the comment above it:

1. `packPlane` in `bitplanes.js` (server): pull one bit out of every weight and pack 8 of them per byte.
2. `parseFrames` in `public/decode.js` (browser): cut complete messages out of a byte stream whose chunks don't line up with them.
3. `applyPlane` in `public/decode.js`: merge a received bitplane into the weights you have so far.
4. `dequantize` in `public/decode.js`: turn those bits back into numbers, filling in the bits that haven't arrived yet.

Work through them in order. `npm test` and the red banner on the page always name the next function that needs work. The server picks up changes to `bitplanes.js` on its own, and for browser files just refresh the page. Once all four work, draw a digit and press **Stream model**. Try it with **Progressive bitplanes** and with the **8-bit baseline**: both send exactly the same bytes, but only one gives you an answer before the download finishes. If you finish early, try sending the planes least significant bit first (reverse the loop in `buildFrames()` in `server.js`), or set `fill = 0` in `dequantize` and watch what happens to the accuracy curve.

The **Diffusion LLM** tab is a bonus with nothing to write. It's the same idea applied to a model's *output*: a chat model that writes its whole answer as blanks and fills them in over several steps, instead of one word at a time. It needs a 1.6 GB model that isn't included in the repo. To try it, install Python and run `python3 -m venv .venv && .venv/bin/pip install torch transformers onnx onnxruntime onnx_ir`, then `.venv/bin/python scripts/setup_llm.py`. That takes about five minutes. It runs best in a browser with WebGPU, such as Chrome.

This workshop builds on *Progressive Transmission and Inference of Deep Learning Models* (Lee et al., 2021), *Any-Precision LLM* (Park et al., 2024) and *P²U* (2025). The diffusion tab uses [SDAR-1.7B-Chat](https://huggingface.co/JetLM/SDAR-1.7B-Chat-b32).
