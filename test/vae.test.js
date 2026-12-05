import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { VAE, Tensor, Adam, seeded, gradcheck } from "../lib/index.js";

/** Tiny 4x4 pictures of two kinds: a vertical bar and a horizontal bar, in any of four positions. */
function bars() {
  const rows = [];
  for (let p = 0; p < 4; p++) {
    rows.push(Array.from({ length: 16 }, (_, i) => (i % 4 === p ? 1 : 0))); // vertical
    rows.push(Array.from({ length: 16 }, (_, i) => (Math.floor(i / 4) === p ? 1 : 0))); // horizontal
  }
  return Tensor.from(rows);
}

test("the loss falls as it trains, and both parts are reported", () => {
  const random = seeded(1);
  const model = new VAE({ inputs: 16, hidden: 24, latent: 2, random });
  const optimizer = new Adam(model.parameters(), { lr: 0.01 });
  const x = bars();
  const first = model.loss(x, seeded(5));
  assert.ok(first.redraw > 0 && Number.isFinite(first.tidy));
  assert.ok(Math.abs(first.loss.item() - (first.redraw + first.tidy + 1)) < 1e-9, "loss = redraw + tidy, up to the constant that was left out");
  for (let step = 0; step < 600; step++) {
    optimizer.zeroGrad();
    model.loss(x, random).loss.backward();
    optimizer.step();
  }
  const last = model.loss(x, seeded(5));
  assert.ok(last.redraw < first.redraw * 0.5, `redraw error ${first.redraw.toFixed(2)} -> ${last.redraw.toFixed(2)}`);
});

test("after training, each picture's own spot on the map draws that picture back", () => {
  const random = seeded(2);
  const model = new VAE({ inputs: 16, hidden: 32, latent: 2, random });
  const optimizer = new Adam(model.parameters(), { lr: 0.01 });
  const x = bars();
  for (let step = 0; step < 1500; step++) {
    optimizer.zeroGrad();
    model.loss(x, random).loss.backward();
    optimizer.step();
  }
  const { mean } = model.encode(x);
  let right = 0;
  for (let row = 0; row < x.rows; row++) {
    const drawn = model.draw([mean.data[row * 2], mean.data[row * 2 + 1]]);
    const same = drawn.every((v, i) => (v > 0.5 ? 1 : 0) === x.data[row * 16 + i]);
    if (same) right++;
  }
  assert.ok(right >= 6, `${right} of 8 pictures redrawn exactly`);
});

test("the gradients of the whole loss are correct", () => {
  const model = new VAE({ inputs: 6, hidden: 5, latent: 2, random: seeded(3) });
  const x = Tensor.from([[1, 0, 0.5, 1, 0, 0.2], [0, 1, 1, 0, 0.7, 0]]);
  const result = gradcheck(() => model.loss(x, seeded(11)).loss, model.parameters());
  assert.ok(result.maxError < 1e-6, `largest error ${result.maxError}`);
});

test("drawing gives one brightness from 0 to 1 per pixel, and nearby points give similar pictures", () => {
  const model = new VAE({ inputs: 16, hidden: 8, latent: 2, random: seeded(4) });
  const a = model.draw([0.5, -0.5]);
  assert.equal(a.length, 16);
  assert.ok(a.every((v) => v >= 0 && v <= 1));
  const near = model.draw([0.51, -0.5]);
  const far = model.draw([-3, 3]);
  const gap = (p, q) => p.reduce((s, v, i) => s + Math.abs(v - q[i]), 0);
  assert.ok(gap(a, near) < gap(a, far));
});

test("saving keeps the drawings, and the half that draws can be saved alone", () => {
  const model = new VAE({ inputs: 16, hidden: 8, latent: 2, random: seeded(6) });
  const whole = VAE.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
  const half = VAE.fromJSON(JSON.parse(JSON.stringify(model.toJSON({ decoderOnly: true }))));
  for (const copy of [whole, half]) {
    const [a, b] = [model.draw([1, -2]), copy.draw([1, -2])];
    assert.ok(a.every((v, i) => Math.abs(v - b[i]) < 1e-3));
  }
  assert.ok(JSON.stringify(model.toJSON({ decoderOnly: true })).length < JSON.stringify(model.toJSON()).length);
  const bad = model.toJSON();
  bad.weights.nonsense = bad.weights.decode1;
  assert.throws(() => VAE.fromJSON(bad), /unknown layer/);
  const short = model.toJSON();
  short.weights.decode1[0].data = btoa("ab");
  assert.throws(() => VAE.fromJSON(short), /do not match/);
});

test("the saved digit-drawing model draws ink in the middle and leaves the corners empty", { skip: !existsSync(new URL("../models/dream.json", import.meta.url)) }, () => {
  const saved = JSON.parse(readFileSync(new URL("../models/dream.json", import.meta.url), "utf8"));
  const model = VAE.fromJSON(saved);
  assert.equal(saved.landmarks.length, 600);
  // Decode the average position of each digit's landmarks: every one should be a confident drawing.
  for (let digit = 0; digit < 10; digit++) {
    const mine = saved.landmarks.filter((l) => l[2] === digit);
    const centre = [0, 1].map((k) => mine.reduce((s, l) => s + l[k], 0) / mine.length);
    const picture = model.draw(centre);
    const ink = picture.reduce((s, v) => s + v, 0);
    assert.ok(ink > 30 && ink < 250, `digit ${digit}: total ink ${ink.toFixed(0)}`);
    for (const corner of [0, 27, 756, 783]) assert.ok(picture[corner] < 0.05, `digit ${digit}: corner ${corner}`);
  }
});
