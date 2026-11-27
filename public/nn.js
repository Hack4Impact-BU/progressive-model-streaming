// GIVEN: the whole "ML runtime" for this workshop. A 2-layer MLP in plain JS.
//
// layers = [{ W: Float32Array (rows*cols, row-major), b: number[], rows, cols }, ...]
// x      = Float32Array of 784 pixels in [0, 1]
//
// Each layer computes y = W x + b; every layer but the last applies ReLU.

export function forward(layers, x) {
  let h = x;
  layers.forEach(({ W, b, rows, cols }, L) => {
    const y = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let s = b[r];
      const off = r * cols;
      for (let c = 0; c < cols; c++) s += W[off + c] * h[c];
      y[r] = L < layers.length - 1 ? Math.max(0, s) : s;
    }
    h = y;
  });
  return h; // logits
}

export function softmax(z) {
  const m = Math.max(...z);
  const e = Array.from(z, v => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}

export const argmax = z => z.reduce((best, v, i) => (v > z[best] ? i : best), 0);

// test = { images: Float32Array[] (each 784, in [0,1]), labels: number[] }
export function accuracy(layers, test) {
  let correct = 0;
  for (let i = 0; i < test.labels.length; i++) {
    if (argmax(forward(layers, test.images[i])) === test.labels[i]) correct++;
  }
  return correct / test.labels.length;
}

// test500.json stores pixels as 0..255 integers; convert once.
export function prepareTestSet(json) {
  return {
    images: json.images.map(px => Float32Array.from(px, v => v / 255)),
    labels: json.labels,
  };
}
