/** Layers and models built on the Tensor engine. */
import { Tensor, softmaxRows } from "./tensor.js";

export const ACTIVATIONS = { relu: (t) => t.relu(), tanh: (t) => t.tanh(), sigmoid: (t) => t.sigmoid() };

/** A fully connected layer: output = input x weights + bias. */
export class Linear {
  constructor(inputs, outputs, { random = Math.random, activation = "relu" } = {}) {
    // Starting weights matter. He scaling suits ReLU; Xavier scaling suits tanh and sigmoid.
    const scale = activation === "relu" ? Math.sqrt(2 / inputs) : Math.sqrt(1 / inputs);
    this.weights = Tensor.randn(inputs, outputs, scale, random);
    this.bias = new Tensor(1, outputs);
  }
  forward(x) {
    return x.matmul(this.weights).add(this.bias);
  }
  parameters() {
    return [this.weights, this.bias];
  }
}

/** A multi-layer perceptron: Linear layers with an activation between them. The last layer is left raw. */
export class MLP {
  /**
   * @param {number[]} sizes such as [2, 16, 16, 3]: 2 inputs, two hidden layers of 16, 3 outputs
   * @param {{activation?: "relu"|"tanh"|"sigmoid", random?: () => number}} [options]
   */
  constructor(sizes, { activation = "tanh", random = Math.random } = {}) {
    if (sizes.length < 2) throw new RangeError("An MLP needs at least an input and an output size");
    if (!ACTIVATIONS[activation]) throw new RangeError(`Unknown activation "${activation}". Use ${Object.keys(ACTIVATIONS).join(", ")}.`);
    this.sizes = sizes;
    this.activation = activation;
    this.layers = sizes.slice(1).map((outputs, i) => new Linear(sizes[i], outputs, { random, activation }));
  }
  forward(x) {
    const act = ACTIVATIONS[this.activation];
    return this.layers.reduce((h, layer, i) => (i < this.layers.length - 1 ? act(layer.forward(h)) : layer.forward(h)), x);
  }
  parameters() {
    return this.layers.flatMap((l) => l.parameters());
  }
  parameterCount() {
    return this.parameters().reduce((n, p) => n + p.data.length, 0);
  }
  /** Save and load. Numbers are rounded to 4 decimal places to keep the file small. */
  toJSON() {
    return { sizes: this.sizes, activation: this.activation, weights: this.parameters().map((p) => Array.from(p.data, (v) => Math.round(v * 1e4) / 1e4)) };
  }
  static fromJSON({ sizes, activation, weights }) {
    const model = new MLP(sizes, { activation });
    const parameters = model.parameters();
    if (!Array.isArray(weights) || weights.length !== parameters.length) throw new RangeError("fromJSON: the saved weights do not match this model shape");
    parameters.forEach((p, i) => {
      if (weights[i].length !== p.data.length) throw new RangeError("fromJSON: the saved weights do not match this model shape");
      p.data.set(weights[i]);
    });
    return model;
  }
  /** Class probabilities for each row of x, as a plain Float64Array (rows x classes). No gradients are kept. */
  probabilities(x) {
    const logits = this.forward(x);
    return softmaxRows(logits.data, logits.rows, logits.cols);
  }
  /** The most likely class for each row of x. */
  predict(x) {
    const logits = this.forward(x);
    const out = new Array(logits.rows);
    for (let r = 0; r < logits.rows; r++) {
      let best = 0;
      for (let c = 1; c < logits.cols; c++) if (logits.data[r * logits.cols + c] > logits.data[r * logits.cols + best]) best = c;
      out[r] = best;
    }
    return out;
  }
}

/** Fraction of rows the model labels correctly. */
export function accuracy(model, x, labels) {
  const predicted = model.predict(x);
  return predicted.filter((p, i) => p === labels[i]).length / labels.length;
}
