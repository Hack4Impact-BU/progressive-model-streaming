// Browser side of the protocol: read the stream, cut it into frames, and turn
// bitplanes back into weights. app.js imports these four functions.

const FRAME_HEADER = 7; // [u32 length LE][u8 kind][u8 layer][u8 plane]

// ─────────────────────────────────────────────────────────────────────────────
// Read the HTTP response body as a stream of byte chunks.
// ─────────────────────────────────────────────────────────────────────────────
// fetch() resolves as soon as the response HEADERS arrive. response.body is a
// ReadableStream; each reader.read() hands us whatever bytes have arrived so far.
// Those chunks have nothing to do with our frame boundaries: one chunk might hold
// half a frame, or the end of one frame and the start of the next.
// onBytes (optional) is called with the size of every chunk, for progress display.
export async function streamModel(url, onFrame, signal, onBytes) {
  const res = await fetch(url, { signal, cache: 'no-store' });
  if (!res.ok) throw new Error(`server said ${res.status}: ${await res.text()}`);
  const reader = res.body.getReader();
  let buf = new Uint8Array(0);
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    onBytes?.(value.length);
    const merged = new Uint8Array(buf.length + value.length);   // append the new chunk
    merged.set(buf);
    merged.set(value, buf.length);
    buf = parseFrames(merged, onFrame);
    if (!(buf instanceof Uint8Array)) throw new Error('parseFrames() must return the leftover bytes as a Uint8Array');
  }
  if (buf.length) throw new Error(`stream ended with ${buf.length} bytes of an incomplete frame`);
}

// ─────────────────────────────────────────────────────────────────────────────
// WORKSHOP FUNCTION 2: peel complete frames off the front of a byte buffer.
// ─────────────────────────────────────────────────────────────────────────────
// buf      Uint8Array that may contain zero or more complete frames, possibly
//          followed by the beginning of an incomplete one.
// onFrame  called as onFrame(kind, layer, plane, payload) once per COMPLETE frame,
//          in order. payload is a Uint8Array view of exactly `length` bytes.
//
// Returns the leftover bytes (the incomplete tail, possibly empty) so the caller
// can append the next chunk to them.
//
// Frame layout:  bytes 0..3  payload length (unsigned 32-bit, little-endian)
//                byte  4     kind     byte 5  layer     byte 6  plane
//                bytes 7..   payload
//
// Hints:  new DataView(buf.buffer, buf.byteOffset, buf.byteLength).getUint32(0, true)
//         buf.subarray(start, end) makes a view without copying
//         loop while there are at least 7 bytes; stop if the payload isn't all here yet
export function parseFrames(buf, onFrame) {
  while (buf.length >= 7) {
    const len = new DataView(buf.buffer, buf.byteOffset, buf.byteLength).getUint32(0, true);
    if (buf.length < 7 + len) break;
    onFrame(buf[4], buf[5], buf[6], buf.subarray(7, 7 + len));
    buf = buf.subarray(7 + len);
  }
  return buf;
}

// ─────────────────────────────────────────────────────────────────────────────
// WORKSHOP FUNCTION 3: merge one received bitplane into the accumulated weights.
// ─────────────────────────────────────────────────────────────────────────────
// qAcc    Uint8Array, one entry per weight; starts as all zeros
// packed  the bitplane exactly as the server's packPlane() produced it:
//         bit (i % 8) of packed[floor(i / 8)] is this plane's bit for weight i
// k       plane index: 0 = most significant (value 128), 7 = least significant (value 1)
//
// Sets bit (7 - k) of qAcc[i] wherever weight i's bit in this plane is 1.
// Modifies qAcc in place; no return value.
export function applyPlane(qAcc, packed, k) {
  for (let i = 0; i < qAcc.length; i++)
    if ((packed[i >> 3] >> (i & 7)) & 1) qAcc[i] |= 1 << (7 - k);
}

// ─────────────────────────────────────────────────────────────────────────────
// WORKSHOP FUNCTION 4: turn the bits received so far back into float weights.
// ─────────────────────────────────────────────────────────────────────────────
// layer      { qAcc, lo, scale, rows, cols }   lo[r], scale[r] are per row
// knownMask  which bit positions of every q have arrived so far
//            (bit 7 = the MSB plane, ..., bit 0 = the LSB plane).
//            After the first 3 planes, knownMask = 0b11100000.
//
// Returns a Float32Array W (row-major, rows*cols) with
//
//     W[r*cols + c] = lo[r] + scale[r] * (qAcc[r*cols + c] + fill)
//
// where fill is our best guess for the bits that haven't arrived: their
// expected value. Each missing bit is 0 or 1 about equally often, so it
// contributes half its place value on average:
//
//     fill = (sum of 2^j over unknown bit positions j) / 2
//          = ((~knownMask) & 0xFF) / 2
//
// Once all 8 planes are here, fill is 0.
export function dequantize({ qAcc, lo, scale, rows, cols }, knownMask) {
  const fill = ((~knownMask) & 0xff) / 2;
  const W = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++)
      W[r * cols + c] = lo[r] + scale[r] * (qAcc[r * cols + c] + fill);
  return W;
}
