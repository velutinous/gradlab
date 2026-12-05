/** A small convolutional network for 28x28 pictures, built on the Tensor engine. */
import { Tensor, softmaxRows } from "./tensor.js";
import { Linear } from "./nn.js";

/**
 * Two rounds of "find patterns, then shrink", followed by two ordinary layers:
 *   28x28 picture
 *   → 8 filters of 5x5  → 24x24, ReLU → pool → 12x12
 *   → 16 filters of 3x3 → 10x10, ReLU → pool → 5x5
 *   → 400 values → 64 → 10 scores
 * The filters are shared across the whole picture, so a stroke is recognised wherever it appears.
 */
export class ConvNet {
  constructor({ random = Math.random, classes = 10, hidden = 64 } = {}) {
    this.config = { classes, hidden };
    const filters = (count, channels, size) => Tensor.randn(count, channels * size * size, Math.sqrt(2 / (channels * size * size)), random);
    this.filters1 = filters(8, 1, 5);
    this.bias1 = new Tensor(1, 8);
    this.filters2 = filters(16, 8, 3);
    this.bias2 = new Tensor(1, 16);
    this.dense = new Linear(16 * 5 * 5, hidden, { random, activation: "relu" });
    this.out = new Linear(hidden, classes, { random, activation: "relu" });
  }

  /** @param {Tensor} x one flattened 28x28 picture per row (n x 784) */
  forward(x, record) {
    const a = x.conv2d(this.filters1, this.bias1, { channels: 1, height: 28, width: 28, size: 5 }).relu();
    record?.push(a); // what the first filters found: 8 maps of 24x24
    const b = a.maxPool2d({ channels: 8, height: 24, width: 24 });
    const c = b.conv2d(this.filters2, this.bias2, { channels: 8, height: 12, width: 12, size: 3 }).relu();
    const d = c.maxPool2d({ channels: 16, height: 10, width: 10 });
    return this.out.forward(this.dense.forward(d).relu());
  }

  parameters() {
    return [this.filters1, this.bias1, this.filters2, this.bias2, ...this.dense.parameters(), ...this.out.parameters()];
  }
  parameterCount() {
    return this.parameters().reduce((n, p) => n + p.data.length, 0);
  }
  probabilities(x) {
    const logits = this.forward(x);
    return softmaxRows(logits.data, logits.rows, logits.cols);
  }
  predict(x) {
    const logits = this.forward(x);
    return Array.from({ length: logits.rows }, (_, r) => {
      let best = 0;
      for (let c = 1; c < logits.cols; c++) if (logits.data[r * logits.cols + c] > logits.data[r * logits.cols + best]) best = c;
      return best;
    });
  }

  toJSON() {
    return { kind: "convnet", config: this.config, weights: this.parameters().map((p) => Array.from(p.data, (v) => Math.round(v * 1e4) / 1e4)) };
  }
  static fromJSON({ config, weights }) {
    const model = new ConvNet(config);
    const parameters = model.parameters();
    if (!Array.isArray(weights) || weights.length !== parameters.length) throw new RangeError("fromJSON: the saved weights do not match this model shape");
    parameters.forEach((p, i) => {
      if (weights[i].length !== p.data.length) throw new RangeError("fromJSON: the saved weights do not match this model shape");
      p.data.set(weights[i]);
    });
    return model;
  }
}
