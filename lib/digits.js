/**
 * Handwritten digits: reading the MNIST file format, and turning a drawing
 * into the 28x28 picture the model expects.
 */

/**
 * Parse an IDX file (the format MNIST is published in), already un-gzipped.
 * @param {Uint8Array} bytes
 * @returns {{dims: number[], data: Uint8Array}} for images dims is [count, 28, 28]; for labels [count]
 */
export function parseIdx(bytes) {
  if (bytes.length < 4 || bytes[0] !== 0 || bytes[1] !== 0) throw new RangeError("Not an IDX file");
  if (bytes[2] !== 0x08) throw new RangeError("Only IDX files of unsigned bytes are supported");
  const rank = bytes[3];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dims = Array.from({ length: rank }, (_, i) => view.getUint32(4 + i * 4)); // big-endian
  const start = 4 + rank * 4;
  const size = dims.reduce((a, b) => a * b, 1);
  if (bytes.length - start !== size) throw new RangeError(`IDX file is ${bytes.length - start} bytes of data, expected ${size}`);
  return { dims, data: bytes.subarray(start) };
}

export const SIZE = 28;

/**
 * Prepare a drawing the way MNIST digits were prepared, so the model sees
 * something like its training data: crop to the ink, scale the longer side to
 * 20 pixels, and place it in a 28x28 frame with its centre of mass in the middle.
 *
 * @param {ArrayLike<number>} ink  brightness per pixel, 0 (empty) to 1 (full ink), row by row
 * @param {number} width
 * @param {number} height
 * @returns {Float64Array|null} 784 values from 0 to 1, or null if nothing was drawn
 */
export function prepareDrawing(ink, width, height) {
  let left = width, right = -1, top = height, bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (ink[y * width + x] > 0.1) {
        if (x < left) left = x;
        if (x > right) right = x;
        if (y < top) top = y;
        if (y > bottom) bottom = y;
      }
    }
  }
  if (right < 0) return null;

  // Shrink the cropped ink so its longer side is 20 pixels. Each small pixel averages the area it covers.
  const boxW = right - left + 1;
  const boxH = bottom - top + 1;
  const scale = 20 / Math.max(boxW, boxH);
  const w = Math.max(1, Math.round(boxW * scale));
  const h = Math.max(1, Math.round(boxH * scale));
  const small = new Float64Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = top + Math.floor((y * boxH) / h);
    const y1 = Math.max(y0 + 1, top + Math.floor(((y + 1) * boxH) / h));
    for (let x = 0; x < w; x++) {
      const x0 = left + Math.floor((x * boxW) / w);
      const x1 = Math.max(x0 + 1, left + Math.floor(((x + 1) * boxW) / w));
      let total = 0;
      for (let sy = y0; sy < y1; sy++) for (let sx = x0; sx < x1; sx++) total += ink[sy * width + sx];
      small[y * w + x] = total / ((y1 - y0) * (x1 - x0));
    }
  }

  // Find the centre of mass and put it at the centre of the frame.
  let mass = 0, cx = 0, cy = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = small[y * w + x];
      mass += v;
      cx += v * x;
      cy += v * y;
    }
  }
  const offsetX = Math.round(SIZE / 2 - 0.5 - cx / mass);
  const offsetY = Math.round(SIZE / 2 - 0.5 - cy / mass);
  const out = new Float64Array(SIZE * SIZE);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tx = x + offsetX;
      const ty = y + offsetY;
      if (tx >= 0 && tx < SIZE && ty >= 0 && ty < SIZE) out[ty * SIZE + tx] = Math.min(1, small[y * w + x]);
    }
  }
  return out;
}

/** Shift a 28x28 picture by whole pixels, filling with empty space. Used to vary the training data. */
export function shiftImage(pixels, dx, dy, out = new Float64Array(SIZE * SIZE), outOffset = 0) {
  for (let y = 0; y < SIZE; y++) {
    const sy = y - dy;
    for (let x = 0; x < SIZE; x++) {
      const sx = x - dx;
      out[outOffset + y * SIZE + x] = sx >= 0 && sx < SIZE && sy >= 0 && sy < SIZE ? pixels[sy * SIZE + sx] : 0;
    }
  }
  return out;
}
