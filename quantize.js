// 8-bit affine quantization of a weight matrix, one range per row (output neuron).
//
//   q[r][c] = round((w[r][c] - lo[r]) / scale[r])   in {0, ..., 255}
//   w[r][c] ≈ lo[r] + scale[r] * q[r][c]

export const BITS = 8;

export function quantizeLayer(W) {
  const rows = W.length;
  const cols = W[0].length;
  const q = new Uint8Array(rows * cols);
  const lo = new Float64Array(rows);
  const scale = new Float64Array(rows);

  for (let r = 0; r < rows; r++) {
    let mn = Infinity, mx = -Infinity;
    for (const w of W[r]) { if (w < mn) mn = w; if (w > mx) mx = w; }
    lo[r] = mn;
    scale[r] = (mx - mn) / 255 || 1;
    for (let c = 0; c < cols; c++) {
      const v = Math.round((W[r][c] - mn) / scale[r]);
      q[r * cols + c] = Math.min(255, Math.max(0, v));
    }
  }
  return { rows, cols, q, lo, scale };
}
