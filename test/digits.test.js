import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Tensor, MLP, parseIdx, prepareDrawing, shiftImage, SIZE } from "../lib/index.js";

const PIXELS = SIZE * SIZE;
const saved = JSON.parse(readFileSync(new URL("../models/digits.json", import.meta.url), "utf8"));
const model = MLP.fromJSON(saved);
const sample = readFileSync(new URL("../data/digits-sample.bin", import.meta.url));
const COUNT = sample.length / (PIXELS + 1);
const digit = (i) => ({ label: sample[i * (PIXELS + 1)], pixels: Float64Array.from(sample.subarray(i * (PIXELS + 1) + 1, (i + 1) * (PIXELS + 1)), (v) => v / 255) });

test("reads the IDX format", () => {
  const images = Uint8Array.from([0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 10, 20, 30, 40]);
  const parsed = parseIdx(images);
  assert.deepEqual(parsed.dims, [2, 1, 2]);
  assert.deepEqual(Array.from(parsed.data), [10, 20, 30, 40]);
  assert.deepEqual(parseIdx(Uint8Array.from([0, 0, 8, 1, 0, 0, 0, 3, 7, 8, 9])).dims, [3]);
  assert.throws(() => parseIdx(Uint8Array.from([1, 2, 3, 4])), /Not an IDX file/);
  assert.throws(() => parseIdx(Uint8Array.from([0, 0, 13, 1, 0, 0, 0, 1, 0])), /unsigned bytes/);
  assert.throws(() => parseIdx(Uint8Array.from([0, 0, 8, 1, 0, 0, 0, 3, 7])), /expected 3/);
});

test("the trained model reads unseen handwriting accurately", () => {
  assert.equal(COUNT, 500);
  const x = new Tensor(COUNT, PIXELS);
  const labels = [];
  for (let i = 0; i < COUNT; i++) {
    const d = digit(i);
    x.data.set(d.pixels, i * PIXELS);
    labels.push(d.label);
  }
  const guesses = model.predict(x);
  const correct = guesses.filter((g, i) => g === labels[i]).length;
  assert.ok(correct / COUNT >= 0.97, `only ${correct} of ${COUNT} correct`);
  for (let d = 0; d < 10; d++) {
    const mine = labels.map((l, i) => (l === d ? i : -1)).filter((i) => i >= 0);
    assert.ok(mine.length >= 30, `the sample has enough ${d}s`);
    const right = mine.filter((i) => guesses[i] === d).length;
    assert.ok(right / mine.length >= 0.9, `digit ${d}: ${right} of ${mine.length}`);
  }
});

test("the saved results are consistent", () => {
  assert.ok(saved.accuracy >= 0.98, `full test set accuracy ${saved.accuracy}`);
  assert.equal(saved.testDigits, 10000);
  assert.equal(saved.confusion.flat().reduce((a, b) => a + b, 0), 10000);
  const diagonal = saved.confusion.reduce((s, row, i) => s + row[i], 0);
  assert.equal(+(diagonal / 10000).toFixed(4), saved.accuracy, "the accuracy matches the confusion table");
  assert.deepEqual(saved.sizes, [784, 128, 64, 10]);
});

test("small shifts do not fool it", () => {
  let correct = 0;
  const n = 200;
  const x = new Tensor(n, PIXELS);
  const labels = [];
  for (let i = 0; i < n; i++) {
    const d = digit(i);
    shiftImage(d.pixels, (i % 5) - 2, ((i * 3) % 5) - 2, x.data, i * PIXELS);
    labels.push(d.label);
  }
  model.predict(x).forEach((g, i) => g === labels[i] && correct++);
  assert.ok(correct / n >= 0.94, `${correct} of ${n} after shifting by up to 2 pixels`);
});

test("shiftImage moves ink and fills with empty space", () => {
  const image = new Float64Array(PIXELS);
  image[5 * SIZE + 5] = 1;
  const moved = shiftImage(image, 2, -1);
  assert.equal(moved[4 * SIZE + 7], 1);
  assert.equal(moved.reduce((a, b) => a + b, 0), 1);
  assert.equal(shiftImage(image, -10, 0).reduce((a, b) => a + b, 0), 0, "ink pushed off the edge is gone");
});

/** Draw a real digit big, and off-centre, on a large canvas: what a person's drawing looks like to the page. */
function enlarge(pixels, canvas, scale, left, top) {
  const ink = new Float64Array(canvas * canvas);
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const v = pixels[y * SIZE + x];
    if (!v) continue;
    for (let sy = 0; sy < scale; sy++) for (let sx = 0; sx < scale; sx++) {
      const tx = left + x * scale + sx, ty = top + y * scale + sy;
      if (tx >= 0 && tx < canvas && ty >= 0 && ty < canvas) ink[ty * canvas + tx] = v;
    }
  }
  return ink;
}

test("a drawing is cropped, scaled to 20 pixels and centred", () => {
  assert.equal(prepareDrawing(new Float64Array(100 * 100), 100, 100), null, "an empty canvas gives nothing");
  // A tall bar in the bottom-right corner of a 200x200 canvas.
  const ink = new Float64Array(200 * 200);
  for (let y = 120; y < 190; y++) for (let x = 170; x < 180; x++) ink[y * 200 + x] = 1;
  const out = prepareDrawing(ink, 200, 200);
  assert.equal(out.length, PIXELS);
  let left = SIZE, right = -1, top = SIZE, bottom = -1, mass = 0, cx = 0, cy = 0;
  out.forEach((v, i) => {
    if (v <= 0) return;
    const x = i % SIZE, y = Math.floor(i / SIZE);
    left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y);
    mass += v; cx += v * x; cy += v * y;
  });
  assert.equal(bottom - top + 1, 20, "the longer side becomes 20 pixels");
  assert.equal(right - left + 1, 3, "the shape keeps its proportions (10 wide by 70 tall)");
  assert.ok(Math.abs(cx / mass - 13.5) <= 0.5 && Math.abs(cy / mass - 13.5) <= 0.5, "centred on its centre of mass");
  assert.ok(out.every((v) => v >= 0 && v <= 1));
});

test("real digits drawn large and off-centre are still read correctly", () => {
  const n = 100;
  const x = new Tensor(n, PIXELS);
  const labels = [];
  for (let i = 0; i < n; i++) {
    const d = digit(i);
    const scale = 4 + (i % 5); // 4x to 8x bigger
    const ink = enlarge(d.pixels, 280, scale, (i * 7) % 50, (i * 11) % 50);
    x.data.set(prepareDrawing(ink, 280, 280), i * PIXELS);
    labels.push(d.label);
  }
  const correct = model.predict(x).filter((g, i) => g === labels[i]).length;
  assert.ok(correct >= 93, `${correct} of ${n} read correctly after the drawing pipeline`);
});

test("saving and loading a model", () => {
  const copy = MLP.fromJSON(JSON.parse(JSON.stringify(model)));
  const x = new Tensor(1, PIXELS, digit(0).pixels);
  assert.deepEqual(copy.predict(x), model.predict(x));
  assert.throws(() => MLP.fromJSON({ sizes: [2, 2], activation: "relu", weights: [] }), /do not match/);
});

// ---------------------------------------------------------------- the convolutional network ---
import { ConvNet, Adam, seeded } from "../lib/index.js";

const savedCnn = JSON.parse(readFileSync(new URL("../models/digits-cnn.json", import.meta.url), "utf8"));
const cnn = ConvNet.fromJSON(savedCnn);

function sampleBatch(count, transform = (pixels) => pixels) {
  const x = new Tensor(count, PIXELS);
  const labels = [];
  for (let i = 0; i < count; i++) {
    const d = digit(i);
    x.data.set(transform(d.pixels, i), i * PIXELS);
    labels.push(d.label);
  }
  return { x, labels };
}

test("the convolutional network beats the plain one", () => {
  assert.ok(savedCnn.accuracy >= 0.99, `full test set accuracy ${savedCnn.accuracy}`);
  assert.ok(savedCnn.accuracy > saved.accuracy, "more accurate than the plain network");
  assert.ok(cnn.parameterCount() < model.parameterCount() / 3, "with under a third of the parameters");
  assert.equal(savedCnn.confusion.flat().reduce((a, b) => a + b, 0), 10000);
  assert.equal(+(savedCnn.confusion.reduce((s, row, i) => s + row[i], 0) / 10000).toFixed(4), savedCnn.accuracy);

  const { x, labels } = sampleBatch(COUNT);
  const correct = cnn.predict(x).filter((g, i) => g === labels[i]).length;
  assert.ok(correct / COUNT >= 0.98, `only ${correct} of ${COUNT} correct on the held-out sample`);
});

test("the convolutional network copes with shifted and redrawn digits", () => {
  const shifted = sampleBatch(200, (pixels, i) => shiftImage(pixels, (i % 5) - 2, ((i * 3) % 5) - 2));
  const a = cnn.predict(shifted.x).filter((g, i) => g === shifted.labels[i]).length;
  assert.ok(a >= 192, `${a} of 200 after shifting`);

  const drawn = sampleBatch(100, (pixels, i) => prepareDrawing(enlarge(pixels, 280, 4 + (i % 5), (i * 7) % 50, (i * 11) % 50), 280, 280));
  const b = cnn.predict(drawn.x).filter((g, i) => g === drawn.labels[i]).length;
  assert.ok(b >= 95, `${b} of 100 through the drawing pipeline`);
});

test("the convolutional network exposes what its first layer found", () => {
  const record = [];
  const { x } = sampleBatch(2);
  const logits = cnn.forward(x, record);
  assert.deepEqual(logits.shape, [2, 10]);
  assert.deepEqual(record[0].shape, [2, 8 * 24 * 24]);
  assert.ok(record[0].data.every((v) => v >= 0), "after ReLU nothing is negative");
  const probs = cnn.probabilities(x);
  assert.ok(Math.abs(probs.slice(0, 10).reduce((a, b) => a + b, 0) - 1) < 1e-12);
});

test("a fresh convolutional network learns", () => {
  const net = new ConvNet({ random: seeded(3) });
  const optimizer = new Adam(net.parameters(), { lr: 0.003 });
  const { x, labels } = sampleBatch(48);
  const before = net.forward(x).crossEntropy(labels).item();
  let loss;
  for (let step = 0; step < 25; step++) {
    optimizer.zeroGrad();
    loss = net.forward(x).crossEntropy(labels);
    loss.backward();
    optimizer.step();
  }
  assert.ok(Math.abs(before - Math.log(10)) < 1.2, `starts near chance (${before})`);
  assert.ok(loss.item() < before * 0.4, `${before} → ${loss.item()}`);
  const copy = ConvNet.fromJSON(JSON.parse(JSON.stringify(net)));
  assert.deepEqual(copy.predict(x), net.predict(x));
  assert.throws(() => ConvNet.fromJSON({ config: {}, weights: [] }), /do not match/);
});
