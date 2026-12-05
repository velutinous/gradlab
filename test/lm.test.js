import test from "node:test";
import assert from "node:assert/strict";
import { TinyGPT, CharTokenizer, sampleWindows, Adam, seeded, gradcheck } from "../lib/index.js";

const small = (extra = {}) => new TinyGPT({ vocab: 7, context: 6, dim: 8, layers: 2, heads: 2, random: seeded(1), ...extra });

test("tokenizer round-trips text and drops unknown characters", () => {
  const t = CharTokenizer.fromText("hello world");
  assert.equal(t.size, 8);
  assert.equal(t.decode(t.encode("hello world")), "hello world");
  assert.equal(t.decode(t.encode("hello, WORLD! low")), "hello  low");
  assert.deepEqual(t.chars, [...t.chars].sort(), "the vocabulary order is fixed, so saved models stay valid");
});

test("the whole transformer passes the gradient check", () => {
  const model = small();
  // Zero-initialised and tiny weights hide bugs: with them, many paths contribute nothing. Give every parameter a real value.
  const random = seeded(2);
  for (const p of model.parameters()) for (let i = 0; i < p.data.length; i++) p.data[i] += (random() - 0.5) * 0.6;
  const batch = [[0, 3, 1, 4, 1, 5, 6], [2, 2, 6, 0, 3]];
  const { maxError, worst } = gradcheck(() => model.loss(batch), model.parameters());
  assert.ok(maxError < 1e-6, `max error ${maxError} at ${JSON.stringify(worst)}`);
});

test("the model cannot see the future", () => {
  const model = small();
  const random = seeded(3);
  for (const p of model.parameters()) for (let i = 0; i < p.data.length; i++) p.data[i] += (random() - 0.5) * 0.6;
  const a = model.forward([1, 2, 3, 4, 5]).toArray();
  const b = model.forward([1, 2, 3, 6, 0]).toArray(); // same start, different ending
  assert.deepEqual(b.slice(0, 3), a.slice(0, 3), "predictions before the change are identical");
  assert.notDeepEqual(b[3], a[3]);
  const shorter = model.forward([1, 2, 3]).toArray();
  for (let r = 0; r < 3; r++) for (let c = 0; c < 7; c++) assert.ok(Math.abs(shorter[r][c] - a[r][c]) < 1e-12);
});

test("attention patterns are valid probabilities over the past only", () => {
  const record = [];
  small().forward([1, 2, 3, 4], record);
  assert.equal(record.length, 4, "2 layers x 2 heads");
  for (const attention of record) {
    assert.deepEqual(attention.shape, [4, 4]);
    attention.toArray().forEach((row, r) => {
      assert.ok(Math.abs(row.reduce((s, v) => s + v, 0) - 1) < 1e-12);
      assert.ok(row.slice(r + 1).every((v) => v === 0), "nothing from later positions");
    });
  }
});

test("an untrained model guesses evenly", () => {
  const loss = small().loss([[0, 1, 2, 3, 4, 5, 6]]).item();
  assert.ok(Math.abs(loss - Math.log(7)) < 0.05, `loss ${loss} should be near ln 7`);
});

test("it learns: memorises a sentence and writes it back", () => {
  const text = "the quick brown fox jumps over the lazy dog. ";
  const tokenizer = CharTokenizer.fromText(text);
  const tokens = tokenizer.encode(text.repeat(4));
  const random = seeded(4);
  const model = new TinyGPT({ vocab: tokenizer.size, context: 16, dim: 32, layers: 1, heads: 2, random });
  const optimizer = new Adam(model.parameters(), { lr: 0.01 });
  let loss;
  for (let step = 0; step < 250; step++) {
    optimizer.zeroGrad();
    loss = model.loss(sampleWindows(tokens, 8, 17, random));
    loss.backward();
    optimizer.step();
  }
  assert.ok(loss.item() < 0.25, `loss ${loss.item()}`);
  const written = tokenizer.decode([...model.generate(tokenizer.encode("the quick brown "), 28, { temperature: 0.01, random })]);
  assert.equal(written, "fox jumps over the lazy dog.");
});

test("generation respects temperature and the context limit", () => {
  const model = small();
  const cold = model.nextProbabilities([1, 2, 3], 0.001);
  assert.ok(Math.max(...cold) > 0.99, "near-zero temperature always picks the favourite");
  const hot = model.nextProbabilities([1, 2, 3], 1000);
  assert.ok(Math.max(...hot) - Math.min(...hot) < 0.01, "very high temperature is nearly uniform");
  const long = [...model.generate([1], 40, { random: seeded(5) })];
  assert.equal(long.length, 40, "it keeps writing past its context by sliding the window");
  assert.ok(long.every((t) => Number.isInteger(t) && t >= 0 && t < 7));
  assert.deepEqual([...model.generate([1], 10, { random: seeded(6) })], [...model.generate([1], 10, { random: seeded(6) })], "same seed, same text");
});

test("save and load gives the same model", () => {
  const model = small();
  const copy = TinyGPT.fromJSON(JSON.parse(JSON.stringify(model)));
  const a = model.forward([1, 2, 3]).toArray().flat();
  const b = copy.forward([1, 2, 3]).toArray().flat();
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-3));
  assert.throws(() => TinyGPT.fromJSON({ config: model.config, weights: [] }), /do not match/);
});

test("mistakes are reported clearly", () => {
  assert.throws(() => small().forward([]), /needs 1 to 6 tokens, got 0/);
  assert.throws(() => small().forward([1, 2, 3, 4, 5, 6, 0]), /needs 1 to 6 tokens, got 7/);
  assert.throws(() => small({ dim: 9 }), /must divide evenly/);
  assert.throws(() => sampleWindows([1, 2], 1, 5), /fewer than one window/);
  assert.equal(small().parameterCount(), 7 * 8 + 6 * 8 + 2 * (16 + 16 + 2 * (3 * 8 * 4 + 4 * 8) + 8 * 32 + 32 + 32 * 8 + 8) + 16 + 8 * 7 + 7);
});
