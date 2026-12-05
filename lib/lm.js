/**
 * A small language model: a decoder-only transformer, the same design as GPT,
 * at a size you can train on a laptop and read in one sitting.
 *
 * It reads text one character at a time and learns to predict the next one.
 * Everything here is built from the Tensor engine in this folder.
 */
import { Tensor, softmaxRows } from "./tensor.js";

/** Maps characters to numbers and back. The vocabulary is every distinct character in the training text. */
export class CharTokenizer {
  constructor(chars) {
    this.chars = [...new Set(chars)].sort();
    this.index = new Map(this.chars.map((c, i) => [c, i]));
  }
  static fromText(text) {
    return new CharTokenizer([...text]);
  }
  get size() {
    return this.chars.length;
  }
  /** Characters the model has never seen are dropped. */
  encode(text) {
    return [...text].map((c) => this.index.get(c)).filter((i) => i !== undefined);
  }
  decode(tokens) {
    return tokens.map((t) => this.chars[t]).join("");
  }
}

const weights = (rows, cols, scale, random) => Tensor.randn(rows, cols, scale, random);

/** One transformer block: attention (look back at earlier characters), then a small network (think about what was found). */
class Block {
  constructor(dim, heads, random) {
    if (dim % heads) throw new RangeError(`dim (${dim}) must divide evenly by heads (${heads})`);
    const headDim = dim / heads;
    this.headDim = headDim;
    this.gain1 = new Tensor(1, dim, new Float64Array(dim).fill(1));
    this.shift1 = new Tensor(1, dim);
    // Each head has its own query, key and value projections, and its own slice of the output projection.
    this.heads = Array.from({ length: heads }, () => ({
      query: weights(dim, headDim, 0.02, random),
      key: weights(dim, headDim, 0.02, random),
      value: weights(dim, headDim, 0.02, random),
      out: weights(headDim, dim, 0.02, random),
    }));
    this.gain2 = new Tensor(1, dim, new Float64Array(dim).fill(1));
    this.shift2 = new Tensor(1, dim);
    this.up = weights(dim, dim * 4, 0.02, random);
    this.upBias = new Tensor(1, dim * 4);
    this.down = weights(dim * 4, dim, 0.02, random);
    this.downBias = new Tensor(1, dim);
  }

  /** @param {Tensor} x one row per position (positions x dim) */
  forward(x, record) {
    const normed = x.layerNorm().mul(this.gain1).add(this.shift1);
    let attended = null;
    for (const head of this.heads) {
      const q = normed.matmul(head.query);
      const k = normed.matmul(head.key);
      const v = normed.matmul(head.value);
      // How much should each position listen to each earlier one? Compare its query with their keys.
      const attention = q.matmul(k.transpose()).mul(1 / Math.sqrt(this.headDim)).softmax({ causal: true });
      record?.push(attention);
      const result = attention.matmul(v).matmul(head.out);
      attended = attended ? attended.add(result) : result;
    }
    x = x.add(attended); // residual: keep what we had, add what attention found
    const normed2 = x.layerNorm().mul(this.gain2).add(this.shift2);
    const thought = normed2.matmul(this.up).add(this.upBias).relu().matmul(this.down).add(this.downBias);
    return x.add(thought);
  }

  parameters() {
    return [this.gain1, this.shift1, ...this.heads.flatMap((h) => [h.query, h.key, h.value, h.out]), this.gain2, this.shift2, this.up, this.upBias, this.down, this.downBias];
  }
}

export class TinyGPT {
  /**
   * @param {object} config
   * @param {number} config.vocab  how many different tokens exist
   * @param {number} config.context  how many tokens back the model can look
   * @param {number} [config.dim]  width of the internal representation
   * @param {number} [config.layers]
   * @param {number} [config.heads]
   */
  constructor({ vocab, context, dim = 48, layers = 2, heads = 4, random = Math.random }) {
    this.config = { vocab, context, dim, layers, heads };
    this.tokenTable = weights(vocab, dim, 0.02, random);
    this.positionTable = weights(context, dim, 0.02, random);
    this.blocks = Array.from({ length: layers }, () => new Block(dim, heads, random));
    this.gain = new Tensor(1, dim, new Float64Array(dim).fill(1));
    this.shift = new Tensor(1, dim);
    this.head = weights(dim, vocab, 0.02, random);
    this.headBias = new Tensor(1, vocab);
  }

  /**
   * @param {number[]} tokens at most `context` of them
   * @param {Tensor[]} [record] if given, each attention pattern is pushed onto it
   * @returns {Tensor} scores for the next token after each position (positions x vocab)
   */
  forward(tokens, record) {
    if (!tokens.length || tokens.length > this.config.context) throw new RangeError(`forward: needs 1 to ${this.config.context} tokens, got ${tokens.length}`);
    let x = this.tokenTable.gather(tokens).add(this.positionTable.gather(tokens.map((_, i) => i)));
    for (const block of this.blocks) x = block.forward(x, record);
    return x.layerNorm().mul(this.gain).add(this.shift).matmul(this.head).add(this.headBias);
  }

  /** Average next-token loss over a batch of token sequences. Each sequence is context + 1 long at most: inputs and the answers shifted by one. */
  loss(sequences) {
    let total = null;
    for (const sequence of sequences) {
      const one = this.forward(sequence.slice(0, -1)).crossEntropy(sequence.slice(1));
      total = total ? total.add(one) : one;
    }
    return total.mul(1 / sequences.length);
  }

  parameters() {
    return [this.tokenTable, this.positionTable, ...this.blocks.flatMap((b) => b.parameters()), this.gain, this.shift, this.head, this.headBias];
  }
  parameterCount() {
    return this.parameters().reduce((n, p) => n + p.data.length, 0);
  }

  /** Probabilities for the next token, given what came before. Temperature below 1 plays safe; above 1 takes more risks. */
  nextProbabilities(tokens, temperature = 1) {
    const recent = tokens.slice(-this.config.context);
    const logits = this.forward(recent);
    const last = logits.data.slice((logits.rows - 1) * logits.cols).map((v) => v / Math.max(temperature, 1e-6));
    return softmaxRows(last, 1, logits.cols);
  }

  /** Write `count` more tokens after `tokens`, one at a time, each drawn from the model's predictions. */
  *generate(tokens, count, { temperature = 0.8, random = Math.random } = {}) {
    const text = [...tokens];
    for (let n = 0; n < count; n++) {
      const probs = this.nextProbabilities(text, temperature);
      let pick = random();
      let token = 0;
      while (token < probs.length - 1 && (pick -= probs[token]) > 0) token++;
      text.push(token);
      yield token;
    }
  }

  /** Save and load. Numbers are rounded to 4 decimal places to keep the file small. */
  toJSON() {
    return { config: this.config, weights: this.parameters().map((p) => Array.from(p.data, (v) => Math.round(v * 1e4) / 1e4)) };
  }
  static fromJSON({ config, weights: saved }) {
    const model = new TinyGPT(config);
    const parameters = model.parameters();
    if (saved.length !== parameters.length) throw new RangeError("fromJSON: the saved weights do not match this model shape");
    parameters.forEach((p, i) => {
      if (saved[i].length !== p.data.length) throw new RangeError("fromJSON: the saved weights do not match this model shape");
      p.data.set(saved[i]);
    });
    return model;
  }
}

/** Cut `count` random training windows of `length` tokens out of a long token list. */
export function sampleWindows(tokens, count, length, random = Math.random) {
  if (tokens.length < length) throw new RangeError(`The text has ${tokens.length} tokens, fewer than one window of ${length}`);
  return Array.from({ length: count }, () => {
    const start = Math.floor(random() * (tokens.length - length + 1));
    return tokens.slice(start, start + length);
  });
}
