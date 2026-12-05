/**
 * Byte-pair encoding: the tokenizer idea behind modern language models.
 *
 * Start with single characters. Find the pair of neighbouring tokens that
 * appears most often and glue it into one new token. Repeat. Common words
 * end up as one token ("the", "you"), rare words as a few pieces.
 */
export class BPETokenizer {
  /**
   * @param {string[]} chars the base alphabet
   * @param {[number, number][]} merges pairs of token ids, in the order they were learned; merge i creates token chars.length + i
   */
  constructor(chars, merges = []) {
    this.chars = [...new Set(chars)].sort();
    this.index = new Map(this.chars.map((c, i) => [c, i]));
    this.merges = merges;
    this.pieces = [...this.chars];
    for (const [a, b] of merges) {
      if (!(a < this.pieces.length && b < this.pieces.length)) throw new RangeError("BPETokenizer: a merge refers to a token that does not exist yet");
      this.pieces.push(this.pieces[a] + this.pieces[b]);
    }
    // Looking up "which merge, if any, joins a and b" must be fast: key = a * size + b.
    this.rank = new Map(merges.map(([a, b], i) => [a * BPETokenizer.#KEY + b, i]));
  }
  static #KEY = 1 << 20;

  /**
   * Learn `count` merges from a text.
   * @returns {{tokenizer: BPETokenizer, tokens: number[]}} the tokenizer, and the text already encoded with it
   */
  static train(text, count) {
    const chars = [...new Set(text)].sort();
    const index = new Map(chars.map((c, i) => [c, i]));
    let tokens = Array.from(text, (c) => index.get(c));
    const pieces = [...chars];
    const merges = [];
    for (let m = 0; m < count; m++) {
      const counts = new Map();
      for (let i = 0; i + 1 < tokens.length; i++) {
        const key = tokens[i] * BPETokenizer.#KEY + tokens[i + 1];
        counts.set(key, (counts.get(key) || 0) + 1);
      }
      // The most frequent pair wins. Ties go to the pair with the smaller ids, so training always gives the same result.
      let best = -1;
      let bestCount = 1; // a pair seen once is not worth a token
      for (const [key, n] of counts) if (n > bestCount || (n === bestCount && best !== -1 && key < best)) (best = key), (bestCount = n);
      if (best === -1) break;
      const a = Math.floor(best / BPETokenizer.#KEY);
      const b = best % BPETokenizer.#KEY;
      const id = pieces.length;
      pieces.push(pieces[a] + pieces[b]);
      merges.push([a, b]);
      tokens = replacePair(tokens, a, b, id);
    }
    return { tokenizer: new BPETokenizer(chars, merges), tokens };
  }

  get size() {
    return this.pieces.length;
  }

  /** Characters outside the alphabet are dropped. */
  encode(text) {
    let tokens = [];
    for (const c of text) {
      const id = this.index.get(c);
      if (id !== undefined) tokens.push(id);
    }
    // Apply merges in the order they were learned: repeatedly take the earliest-learned merge present.
    while (tokens.length > 1) {
      let first = Infinity;
      for (let i = 0; i + 1 < tokens.length; i++) {
        const rank = this.rank.get(tokens[i] * BPETokenizer.#KEY + tokens[i + 1]);
        if (rank !== undefined && rank < first) first = rank;
      }
      if (first === Infinity) break;
      const [a, b] = this.merges[first];
      tokens = replacePair(tokens, a, b, this.chars.length + first);
    }
    return tokens;
  }

  decode(tokens) {
    return tokens.map((t) => this.pieces[t]).join("");
  }

  toJSON() {
    return { chars: this.chars, merges: this.merges };
  }
  static fromJSON({ chars, merges }) {
    return new BPETokenizer(chars, merges);
  }
}

function replacePair(tokens, a, b, id) {
  const out = [];
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] === a && tokens[i + 1] === b) {
      out.push(id);
      i++;
    } else out.push(tokens[i]);
  }
  return out;
}
