/**
 * A small reverse-mode automatic differentiation engine.
 *
 * A Tensor is a matrix (rows x cols) of numbers. Every operation returns a new
 * Tensor that remembers what it was made from, so calling backward() on a final
 * loss walks the calculation in reverse and fills in .grad for everything that
 * contributed: the derivative of the loss with respect to each number.
 */
export class Tensor {
  /**
   * @param {number} rows
   * @param {number} cols
   * @param {Float64Array|number[]} [data] row-major values; zeros when omitted
   */
  constructor(rows, cols, data) {
    if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) throw new RangeError(`Bad shape ${rows}x${cols}`);
    this.rows = rows;
    this.cols = cols;
    this.data = data ? Float64Array.from(data) : new Float64Array(rows * cols);
    if (this.data.length !== rows * cols) throw new RangeError(`Expected ${rows * cols} values for a ${rows}x${cols} tensor, got ${this.data.length}`);
    this.grad = new Float64Array(rows * cols);
    this.parents = [];
    this.backwardStep = null;
  }

  static from(rowsOfNumbers) {
    const rows = rowsOfNumbers.length;
    const cols = rowsOfNumbers[0].length;
    if (rowsOfNumbers.some((r) => r.length !== cols)) throw new RangeError("Every row must be the same length");
    return new Tensor(rows, cols, rowsOfNumbers.flat());
  }
  static scalar(value) {
    return new Tensor(1, 1, [value]);
  }
  /** Random values from a normal distribution, scaled. `random` returns numbers in [0, 1). */
  static randn(rows, cols, scale = 1, random = Math.random) {
    const t = new Tensor(rows, cols);
    for (let i = 0; i < t.data.length; i++) {
      // Box-Muller: two uniform numbers make one normally distributed number.
      const u = 1 - random();
      const v = random();
      t.data[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * scale;
    }
    return t;
  }

  get shape() {
    return [this.rows, this.cols];
  }
  /** The single value of a 1x1 tensor. */
  item() {
    if (this.data.length !== 1) throw new RangeError(`item() needs a 1x1 tensor, this is ${this.rows}x${this.cols}`);
    return this.data[0];
  }
  toArray() {
    return Array.from({ length: this.rows }, (_, r) => Array.from(this.data.subarray(r * this.cols, (r + 1) * this.cols)));
  }

  /** Make a result tensor wired to its inputs. `step(out)` adds each input's share of out.grad to that input. */
  #result(rows, cols, parents, step) {
    const out = new Tensor(rows, cols);
    out.parents = parents;
    out.backwardStep = () => step(out);
    return out;
  }

  /**
   * How `other` lines up with this tensor: same shape, one row repeated down
   * (a bias added to every example), or a single number.
   */
  #align(other, op) {
    if (other.rows === this.rows && other.cols === this.cols) return (i) => i;
    if (other.rows === 1 && other.cols === this.cols) return (i) => i % this.cols;
    if (other.rows === 1 && other.cols === 1) return () => 0;
    throw new RangeError(`${op}: shapes ${this.rows}x${this.cols} and ${other.rows}x${other.cols} do not line up`);
  }

  add(other) {
    other = lift(other);
    const at = this.#align(other, "add");
    const out = this.#result(this.rows, this.cols, [this, other], (o) => {
      for (let i = 0; i < o.grad.length; i++) {
        this.grad[i] += o.grad[i];
        other.grad[at(i)] += o.grad[i];
      }
    });
    for (let i = 0; i < out.data.length; i++) out.data[i] = this.data[i] + other.data[at(i)];
    return out;
  }

  /** Element by element multiplication (not matrix multiplication: see matmul). */
  mul(other) {
    other = lift(other);
    const at = this.#align(other, "mul");
    const out = this.#result(this.rows, this.cols, [this, other], (o) => {
      for (let i = 0; i < o.grad.length; i++) {
        this.grad[i] += other.data[at(i)] * o.grad[i];
        other.grad[at(i)] += this.data[i] * o.grad[i];
      }
    });
    for (let i = 0; i < out.data.length; i++) out.data[i] = this.data[i] * other.data[at(i)];
    return out;
  }

  neg() {
    return this.mul(-1);
  }
  sub(other) {
    return this.add(lift(other).neg());
  }

  /** Matrix multiplication: (n x k) times (k x m) gives (n x m). */
  matmul(other) {
    if (this.cols !== other.rows) throw new RangeError(`matmul: ${this.rows}x${this.cols} times ${other.rows}x${other.cols} does not fit`);
    const n = this.rows;
    const k = this.cols;
    const m = other.cols;
    const a = this.data;
    const b = other.data;
    const out = this.#result(n, m, [this, other], (o) => {
      // dL/dA = dL/dOut times B-transposed, and dL/dB = A-transposed times dL/dOut.
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < m; j++) {
          const g = o.grad[i * m + j];
          if (g === 0) continue;
          for (let x = 0; x < k; x++) {
            this.grad[i * k + x] += g * b[x * m + j];
            other.grad[x * m + j] += g * a[i * k + x];
          }
        }
      }
    });
    for (let i = 0; i < n; i++) {
      for (let x = 0; x < k; x++) {
        const av = a[i * k + x];
        if (av === 0) continue;
        for (let j = 0; j < m; j++) out.data[i * m + j] += av * b[x * m + j];
      }
    }
    return out;
  }

  /** Apply a function to every element. `slope(x, y)` is its derivative, given input x and output y. */
  #map(fn, slope) {
    const out = this.#result(this.rows, this.cols, [this], (o) => {
      for (let i = 0; i < o.grad.length; i++) this.grad[i] += slope(this.data[i], o.data[i]) * o.grad[i];
    });
    for (let i = 0; i < out.data.length; i++) out.data[i] = fn(this.data[i]);
    return out;
  }

  relu() {
    return this.#map((x) => (x > 0 ? x : 0), (x) => (x > 0 ? 1 : 0));
  }
  tanh() {
    return this.#map(Math.tanh, (_, y) => 1 - y * y);
  }
  sigmoid() {
    return this.#map(sigmoid, (_, y) => y * (1 - y));
  }
  exp() {
    return this.#map(Math.exp, (_, y) => y);
  }
  log() {
    return this.#map(Math.log, (x) => 1 / x);
  }
  pow(exponent) {
    return this.#map((x) => x ** exponent, (x) => exponent * x ** (exponent - 1));
  }

  /** Swap rows and columns. */
  transpose() {
    const { rows, cols } = this;
    const out = this.#result(cols, rows, [this], (o) => {
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) this.grad[r * cols + c] += o.grad[c * rows + r];
    });
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out.data[c * rows + r] = this.data[r * cols + c];
    return out;
  }

  /**
   * Pick rows by index, with repeats allowed: an embedding lookup.
   * `this` is a table with one row per token; the result has one row per index.
   */
  gather(indices) {
    const { rows, cols } = this;
    for (const i of indices) if (!Number.isInteger(i) || i < 0 || i >= rows) throw new RangeError(`gather: index ${i} is not a row from 0 to ${rows - 1}`);
    const out = this.#result(indices.length, cols, [this], (o) => {
      indices.forEach((index, r) => {
        for (let c = 0; c < cols; c++) this.grad[index * cols + c] += o.grad[r * cols + c];
      });
    });
    indices.forEach((index, r) => out.data.set(this.data.subarray(index * cols, (index + 1) * cols), r * cols));
    return out;
  }

  /**
   * Turn each row into probabilities that add up to 1.
   * With `causal: true`, row i may only spread its probability over columns 0..i.
   * That is the mask that stops a language model from looking at later text.
   */
  softmax({ causal = false } = {}) {
    const { rows, cols } = this;
    if (causal && rows !== cols) throw new RangeError(`softmax: a causal mask needs a square tensor, this is ${rows}x${cols}`);
    const out = this.#result(rows, cols, [this], (o) => {
      // For one row with probabilities p and incoming gradient g: dx_j = p_j * (g_j - sum_k p_k g_k).
      for (let r = 0; r < rows; r++) {
        const width = causal ? r + 1 : cols;
        let dot = 0;
        for (let c = 0; c < width; c++) dot += o.data[r * cols + c] * o.grad[r * cols + c];
        for (let c = 0; c < width; c++) this.grad[r * cols + c] += o.data[r * cols + c] * (o.grad[r * cols + c] - dot);
      }
    });
    for (let r = 0; r < rows; r++) {
      const width = causal ? r + 1 : cols;
      let max = -Infinity;
      for (let c = 0; c < width; c++) max = Math.max(max, this.data[r * cols + c]);
      let total = 0;
      for (let c = 0; c < width; c++) total += out.data[r * cols + c] = Math.exp(this.data[r * cols + c] - max);
      for (let c = 0; c < width; c++) out.data[r * cols + c] /= total;
    }
    return out;
  }

  /**
   * Layer normalisation: shift and scale each row to mean 0 and variance 1.
   * It keeps the numbers flowing through a deep network in a steady range.
   */
  layerNorm(epsilon = 1e-5) {
    const { rows, cols } = this;
    const spread = new Float64Array(rows);
    const out = this.#result(rows, cols, [this], (o) => {
      // With y = (x - mean) / spread: dx = (g - mean(g) - y * mean(g * y)) / spread.
      for (let r = 0; r < rows; r++) {
        let meanG = 0;
        let meanGY = 0;
        for (let c = 0; c < cols; c++) {
          meanG += o.grad[r * cols + c];
          meanGY += o.grad[r * cols + c] * o.data[r * cols + c];
        }
        meanG /= cols;
        meanGY /= cols;
        for (let c = 0; c < cols; c++) this.grad[r * cols + c] += (o.grad[r * cols + c] - meanG - o.data[r * cols + c] * meanGY) / spread[r];
      }
    });
    for (let r = 0; r < rows; r++) {
      let mean = 0;
      for (let c = 0; c < cols; c++) mean += this.data[r * cols + c];
      mean /= cols;
      let variance = 0;
      for (let c = 0; c < cols; c++) variance += (this.data[r * cols + c] - mean) ** 2;
      spread[r] = Math.sqrt(variance / cols + epsilon);
      for (let c = 0; c < cols; c++) out.data[r * cols + c] = (this.data[r * cols + c] - mean) / spread[r];
    }
    return out;
  }

  /**
   * 2D convolution: slide small filters over each image to detect local patterns such as edges and curves.
   *
   * `this` holds one image per row, flattened as channels x height x width.
   * `filters` has one row per filter, flattened as channels x size x size. `bias` is 1 x (number of filters).
   * The result has one row per image, flattened as filters x outHeight x outWidth.
   */
  conv2d(filters, bias, { channels, height, width, size, padding = 0 }) {
    if (this.cols !== channels * height * width) throw new RangeError(`conv2d: rows of ${this.cols} values are not ${channels}x${height}x${width} images`);
    if (filters.cols !== channels * size * size) throw new RangeError(`conv2d: filters of ${filters.cols} values are not ${channels}x${size}x${size}`);
    const count = filters.rows;
    if (bias.rows !== 1 || bias.cols !== count) throw new RangeError(`conv2d: bias must be 1x${count}`);
    const outH = height + 2 * padding - size + 1;
    const outW = width + 2 * padding - size + 1;
    if (outH < 1 || outW < 1) throw new RangeError("conv2d: the filter is larger than the image");
    const n = this.rows;
    const x = this.data;
    const w = filters.data;
    const outSize = outH * outW;

    // The same loop serves both directions: forward adds x*w into the output, backward sends the output's gradient to x and w.
    const sweep = (visit) => {
      for (let i = 0; i < n; i++) {
        const xBase = i * this.cols;
        for (let f = 0; f < count; f++) {
          const oBase = i * count * outSize + f * outSize;
          for (let c = 0; c < channels; c++) {
            for (let ky = 0; ky < size; ky++) {
              const yLo = Math.max(0, padding - ky);
              const yHi = Math.min(outH, height + padding - ky);
              for (let kx = 0; kx < size; kx++) {
                const wi = f * filters.cols + (c * size + ky) * size + kx;
                const xLo = Math.max(0, padding - kx);
                const xHi = Math.min(outW, width + padding - kx);
                for (let oy = yLo; oy < yHi; oy++) {
                  const xRow = xBase + (c * height + oy + ky - padding) * width + kx - padding;
                  const oRow = oBase + oy * outW;
                  visit(wi, xRow, oRow, xLo, xHi);
                }
              }
            }
          }
        }
      }
    };

    const out = this.#result(n, count * outSize, [this, filters, bias], (o) => {
      const g = o.grad;
      const gx = this.grad;
      const gw = filters.grad;
      sweep((wi, xRow, oRow, lo, hi) => {
        const weight = w[wi];
        let acc = 0;
        for (let ox = lo; ox < hi; ox++) {
          const grad = g[oRow + ox];
          gx[xRow + ox] += weight * grad;
          acc += x[xRow + ox] * grad;
        }
        gw[wi] += acc;
      });
      for (let i = 0; i < n; i++) for (let f = 0; f < count; f++) {
        let total = 0;
        const base = (i * count + f) * outSize;
        for (let p = 0; p < outSize; p++) total += g[base + p];
        bias.grad[f] += total;
      }
    });
    const y = out.data;
    for (let i = 0; i < n; i++) for (let f = 0; f < count; f++) y.fill(bias.data[f], (i * count + f) * outSize, (i * count + f + 1) * outSize);
    sweep((wi, xRow, oRow, lo, hi) => {
      const weight = w[wi];
      for (let ox = lo; ox < hi; ox++) y[oRow + ox] += weight * x[xRow + ox];
    });
    return out;
  }

  /**
   * Max pooling: shrink each image by keeping only the strongest value in every size x size block.
   * It makes the network care less about exactly where a pattern is.
   */
  maxPool2d({ channels, height, width, size = 2 }) {
    if (this.cols !== channels * height * width) throw new RangeError(`maxPool2d: rows of ${this.cols} values are not ${channels}x${height}x${width} images`);
    if (height % size || width % size) throw new RangeError(`maxPool2d: ${height}x${width} does not divide into ${size}x${size} blocks`);
    const outH = height / size;
    const outW = width / size;
    const n = this.rows;
    const winners = new Int32Array(n * channels * outH * outW); // where each maximum came from
    const out = this.#result(n, channels * outH * outW, [this], (o) => {
      for (let i = 0; i < winners.length; i++) this.grad[winners[i]] += o.grad[i]; // only the winner gets the gradient
    });
    let k = 0;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < channels; c++) {
        const base = i * this.cols + c * height * width;
        for (let oy = 0; oy < outH; oy++) {
          for (let ox = 0; ox < outW; ox++) {
            let best = -Infinity;
            let at = -1;
            for (let dy = 0; dy < size; dy++) {
              for (let dx = 0; dx < size; dx++) {
                const index = base + (oy * size + dy) * width + ox * size + dx;
                if (this.data[index] > best) {
                  best = this.data[index];
                  at = index;
                }
              }
            }
            out.data[k] = best;
            winners[k++] = at;
          }
        }
      }
    }
    return out;
  }

  /** Add up every element into a 1x1 tensor. */
  sum() {
    const out = this.#result(1, 1, [this], (o) => {
      for (let i = 0; i < this.grad.length; i++) this.grad[i] += o.grad[0];
    });
    let total = 0;
    for (const v of this.data) total += v;
    out.data[0] = total;
    return out;
  }
  mean() {
    return this.sum().mul(1 / this.data.length);
  }

  /**
   * Classification loss: softmax followed by cross-entropy, averaged over the rows.
   * `this` holds one row of raw scores per example; `labels[i]` is the correct column for row i.
   * Done as one step because the combined derivative is simply (probabilities - truth),
   * and because doing the two halves separately overflows on large scores.
   */
  crossEntropy(labels) {
    if (labels.length !== this.rows) throw new RangeError(`crossEntropy: ${this.rows} rows but ${labels.length} labels`);
    const { rows, cols } = this;
    const probs = softmaxRows(this.data, rows, cols);
    const out = this.#result(1, 1, [this], (o) => {
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) this.grad[r * cols + c] += ((probs[r * cols + c] - (labels[r] === c ? 1 : 0)) / rows) * o.grad[0];
      }
    });
    let loss = 0;
    for (let r = 0; r < rows; r++) {
      const label = labels[r];
      if (!Number.isInteger(label) || label < 0 || label >= cols) throw new RangeError(`crossEntropy: label ${label} is not a column from 0 to ${cols - 1}`);
      loss -= Math.log(Math.max(probs[r * cols + label], 1e-300));
    }
    out.data[0] = loss / rows;
    return out;
  }

  /** Mean squared error against a tensor of targets. */
  mse(target) {
    return this.sub(target).pow(2).mean();
  }

  /**
   * Fill in .grad for every tensor this one was computed from.
   * Call it on a 1x1 loss. Gradients add up across calls, so zero them between steps.
   */
  backward() {
    if (this.data.length !== 1) throw new RangeError("backward() starts from a 1x1 tensor, such as a loss");
    // Order the calculation so each tensor comes after everything it was made from...
    const order = [];
    const seen = new Set();
    const stack = [[this, 0]]; // an explicit stack, so very deep calculations cannot overflow the call stack
    seen.add(this);
    while (stack.length) {
      const top = stack[stack.length - 1];
      const [node, next] = top;
      if (next < node.parents.length) {
        top[1]++;
        const parent = node.parents[next];
        if (!seen.has(parent)) {
          seen.add(parent);
          stack.push([parent, 0]);
        }
      } else {
        order.push(node);
        stack.pop();
      }
    }
    // ...then walk it backwards, handing each tensor's gradient to its inputs.
    this.grad[0] = 1;
    for (let i = order.length - 1; i >= 0; i--) order[i].backwardStep?.();
  }

  zeroGrad() {
    this.grad.fill(0);
  }
}

const lift = (value) => (value instanceof Tensor ? value : Tensor.scalar(value));
const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x))); // both branches avoid overflow

/** Turn each row of scores into probabilities that add up to 1. Subtracting the row maximum keeps exp() in range. */
export function softmaxRows(data, rows, cols) {
  const out = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    let max = -Infinity;
    for (let c = 0; c < cols; c++) max = Math.max(max, data[r * cols + c]);
    let total = 0;
    for (let c = 0; c < cols; c++) total += out[r * cols + c] = Math.exp(data[r * cols + c] - max);
    for (let c = 0; c < cols; c++) out[r * cols + c] /= total;
  }
  return out;
}
