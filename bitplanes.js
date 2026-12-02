// ─────────────────────────────────────────────────────────────────────────────
// WORKSHOP FUNCTION 1 (server): extract one bitplane and pack it 8 weights per byte.
// ─────────────────────────────────────────────────────────────────────────────
//
// q     Uint8Array of quantized weights (each 0..255), row-major
// k     plane index: k = 0 is the MOST significant bit (value 128),
//                    k = 7 is the LEAST significant bit (value 1)
//
// Returns a Uint8Array of length ceil(q.length / 8) where
//
//     bit (i % 8) of byte floor(i / 8)  ==  bit (7 - k) of q[i]
//
// i.e. weight 0 goes into the lowest bit of byte 0, weight 1 into the next bit,
// ..., weight 8 into the lowest bit of byte 1, and so on.
//
// Example: q = [0b10000000, 0b00000000, 0b11111111], k = 0
//          -> MSBs are 1, 0, 1 -> one byte: 0b00000101 = 5
//
// Hints:  (x >> s) & 1      reads bit s of x
//         out[j] |= 1 << b   sets bit b of out[j]
//         i >> 3 is floor(i / 8),  i & 7 is i % 8

export function packPlane(q, k) {
  const out = new Uint8Array(Math.ceil(q.length / 8));
  for (let i = 0; i < q.length; i++)
    if ((q[i] >> (7 - k)) & 1) out[i >> 3] |= 1 << (i & 7);
  return out;
}
