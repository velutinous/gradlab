/**
 * Word vectors: every word becomes a list of numbers, learned so that words
 * used in similar company end up close together. Nobody tells the model what
 * any word means. (Skip-gram with negative sampling; Mikolov et al., 2013.)
 */
import { Tensor } from "./tensor.js";
import { Adam } from "./optim.js";

/** Lower-case words, keeping apostrophes inside them ("know'st") but not around them. */
export function tokenizeWords(text) {
  return (String(text).toLowerCase().match(/[a-z']+/g) || []).map((w) => w.replace(/^'+|'+$/g, "")).filter(Boolean);
}

/** The words that appear at least `minCount` times, most frequent first, with their counts. */
export function buildVocab(words, minCount = 5) {
  const counts = new Map();
  for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
  const kept = [...counts].filter(([, n]) => n >= minCount).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  return { vocab: kept.map(([w]) => w), counts: kept.map(([, n]) => n) };
}

/**
 * Learn a vector for every word in the vocabulary.
 *
 * The training question is simple: given two words, did they really appear near each
 * other in the text, or is this a random pairing? Getting good at that forces words that
 * keep the same company to have similar vectors.
 *
 * @param {string[]} words the text, as a list of words
 * @param {{dim?: number, window?: number, negatives?: number, batch?: number, steps?: number, minCount?: number, lr?: number, random?: () => number, onProgress?: (step: number, loss: number) => void}} [options]
 * @returns {WordVectors}
 */
export function trainWordVectors(words, { dim = 32, window = 4, negatives = 5, batch = 256, steps = 4000, minCount = 5, lr = 0.01, random = Math.random, onProgress } = {}) {
  const { vocab, counts } = buildVocab(words, minCount);
  if (vocab.length < 2) throw new RangeError("trainWordVectors: the text has too few repeated words to learn from");
  const id = new Map(vocab.map((w, i) => [w, i]));
  const total = words.length;

  // Very common words ("the", "and") appear next to everything and teach little, so most of their occurrences are skipped.
  const keepChance = counts.map((n) => Math.min(1, Math.sqrt(1e-3 / (n / total)) + 1e-3 / (n / total)));
  const sequence = [];
  for (const w of words) {
    const i = id.get(w);
    if (i !== undefined && random() < keepChance[i]) sequence.push(i);
  }
  if (sequence.length < 2) throw new RangeError("trainWordVectors: the text is too short");

  // Random "wrong" words are drawn in proportion to frequency^0.75, which gives rarer words a fairer share.
  const cumulative = new Float64Array(vocab.length);
  let sum = 0;
  counts.forEach((n, i) => (cumulative[i] = sum += Math.pow(n, 0.75)));
  const drawNegative = () => {
    const target = random() * sum;
    let low = 0, high = vocab.length - 1;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (cumulative[mid] < target) low = mid + 1;
      else high = mid;
    }
    return low;
  };

  const meaning = Tensor.randn(vocab.length, dim, 0.1, random); // the vectors we keep
  const company = Tensor.randn(vocab.length, dim, 0.1, random); // a second set, for words in the role of "neighbour"
  const optimizer = new Adam([meaning, company], { lr });
  const ones = new Tensor(dim, 1);
  ones.data.fill(1);

  for (let step = 1; step <= steps; step++) {
    const centre = [], other = [], sign = [];
    while (centre.length < batch * (1 + negatives)) {
      const i = Math.floor(random() * sequence.length);
      const j = i + (1 + Math.floor(random() * window)) * (random() < 0.5 ? -1 : 1);
      if (j < 0 || j >= sequence.length) continue;
      centre.push(sequence[i]); other.push(sequence[j]); sign.push(1); // a real pair
      for (let k = 0; k < negatives; k++) { centre.push(sequence[i]); other.push(drawNegative()); sign.push(-1); } // made-up pairs
    }
    const signs = new Tensor(sign.length, 1);
    signs.data.set(sign);
    optimizer.lr = lr * (1 - 0.9 * (step / steps));
    optimizer.zeroGrad();
    // Score of a pair = dot product of the two vectors. Real pairs should score high, made-up pairs low.
    const score = meaning.gather(centre).mul(company.gather(other)).matmul(ones);
    const loss = score.mul(signs).sigmoid().log().mean().neg();
    loss.backward();
    optimizer.step();
    if (onProgress && (step % 500 === 0 || step === steps)) onProgress(step, loss.item());
  }
  return new WordVectors(vocab, dim, meaning.data);
}

/** A trained set of word vectors. Each is scaled to length 1, so "similar" means "pointing the same way". */
export class WordVectors {
  /**
   * @param {string[]} vocab
   * @param {number} dim
   * @param {ArrayLike<number>} data vocab.length x dim numbers, row by row
   */
  constructor(vocab, dim, data) {
    if (data.length !== vocab.length * dim) throw new RangeError("WordVectors: the data does not match the vocabulary and dimension");
    this.vocab = vocab;
    this.dim = dim;
    this.index = new Map(vocab.map((w, i) => [w, i]));
    this.data = new Float64Array(data.length);
    for (let i = 0; i < vocab.length; i++) {
      let length = 0;
      for (let k = 0; k < dim; k++) length += data[i * dim + k] ** 2;
      length = Math.sqrt(length) || 1;
      for (let k = 0; k < dim; k++) this.data[i * dim + k] = data[i * dim + k] / length;
    }
  }

  has(word) {
    return this.index.has(String(word).toLowerCase());
  }

  /** The vector for a word, or null if the word was not in the text often enough. */
  vector(word) {
    const i = this.index.get(String(word).toLowerCase());
    return i === undefined ? null : this.data.subarray(i * this.dim, (i + 1) * this.dim);
  }

  /** How alike two words are, from -1 to 1, or null if either is unknown. */
  similarity(a, b) {
    const [x, y] = [this.vector(a), this.vector(b)];
    if (!x || !y) return null;
    let dot = 0;
    for (let k = 0; k < this.dim; k++) dot += x[k] * y[k];
    return dot;
  }

  /** The `count` words most like this one, best first, or null if the word is unknown. */
  nearest(word, count = 10) {
    const x = this.vector(word);
    if (!x) return null;
    const self = this.index.get(String(word).toLowerCase());
    const scored = [];
    for (let i = 0; i < this.vocab.length; i++) {
      if (i === self) continue;
      let dot = 0;
      for (let k = 0; k < this.dim; k++) dot += x[k] * this.data[i * this.dim + k];
      scored.push({ word: this.vocab[i], similarity: dot });
    }
    return scored.sort((a, b) => b.similarity - a.similarity).slice(0, count);
  }

  /**
   * Save compactly: each number becomes one byte (-127 to 127), packed as base64.
   * That loses a little precision and makes the file about eight times smaller than text numbers.
   */
  toJSON() {
    const bytes = new Uint8Array(this.data.length);
    for (let i = 0; i < this.data.length; i++) bytes[i] = Math.round(this.data[i] * 127) & 0xff;
    let binary = "";
    for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return { vocab: this.vocab, dim: this.dim, vectors: btoa(binary) };
  }

  static fromJSON({ vocab, dim, vectors }) {
    const binary = atob(vectors);
    const data = new Float64Array(binary.length);
    for (let i = 0; i < binary.length; i++) data[i] = ((binary.charCodeAt(i) << 24) >> 24) / 127; // read each byte as signed
    return new WordVectors(vocab, dim, data);
  }
}

/**
 * Flatten a few vectors onto a 2D map, keeping as much of their spread as two axes can
 * (principal component analysis, by power iteration). Returns one [x, y] per vector.
 */
export function flatten2D(vectors, dim) {
  const n = vectors.length;
  const mean = new Float64Array(dim);
  for (const v of vectors) for (let k = 0; k < dim; k++) mean[k] += v[k] / n;
  const centred = vectors.map((v) => Float64Array.from(v, (x, k) => x - mean[k]));
  const axes = [];
  for (let a = 0; a < 2; a++) {
    let axis = Float64Array.from({ length: dim }, (_, k) => Math.sin(k * 12.9898 + a * 78.233)); // a fixed start, so the map is repeatable
    for (let round = 0; round < 60; round++) {
      const next = new Float64Array(dim);
      for (const v of centred) {
        let dot = 0;
        for (let k = 0; k < dim; k++) dot += v[k] * axis[k];
        for (let k = 0; k < dim; k++) next[k] += dot * v[k];
      }
      for (const done of axes) { // stay at right angles to the axes already found
        let dot = 0;
        for (let k = 0; k < dim; k++) dot += next[k] * done[k];
        for (let k = 0; k < dim; k++) next[k] -= dot * done[k];
      }
      const length = Math.sqrt(next.reduce((s, x) => s + x * x, 0)) || 1;
      axis = next.map((x) => x / length);
    }
    axes.push(axis);
  }
  return centred.map((v) => axes.map((axis) => v.reduce((s, x, k) => s + x * axis[k], 0)));
}
