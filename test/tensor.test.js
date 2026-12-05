import test from "node:test";
import assert from "node:assert/strict";
import { Tensor, softmaxRows, gradcheck, seeded } from "../lib/index.js";

const rand = (rows, cols, seed) => Tensor.randn(rows, cols, 1, seeded(seed));
const TOLERANCE = 1e-6;
const check = (name, fn, inputs) =>
  test(`gradient: ${name}`, () => {
    const { maxError, worst } = gradcheck(fn, inputs);
    assert.ok(maxError < TOLERANCE, `max error ${maxError} at ${JSON.stringify(worst)}`);
  });

test("values: the basic operations compute what they should", () => {
  const a = Tensor.from([[1, 2], [3, 4]]);
  const b = Tensor.from([[5, 6], [7, 8]]);
  assert.deepEqual(a.add(b).toArray(), [[6, 8], [10, 12]]);
  assert.deepEqual(a.sub(b).toArray(), [[-4, -4], [-4, -4]]);
  assert.deepEqual(a.mul(b).toArray(), [[5, 12], [21, 32]]);
  assert.deepEqual(a.matmul(b).toArray(), [[19, 22], [43, 50]]);
  assert.deepEqual(a.add(Tensor.from([[10, 20]])).toArray(), [[11, 22], [13, 24]], "a row is added to every row");
  assert.deepEqual(a.mul(2).toArray(), [[2, 4], [6, 8]]);
  assert.deepEqual(Tensor.from([[-1, 0, 2]]).relu().toArray(), [[0, 0, 2]]);
  assert.equal(a.sum().item(), 10);
  assert.equal(a.mean().item(), 2.5);
  assert.equal(a.mse(b).item(), 16);
  assert.deepEqual(a.shape, [2, 2]);
});

test("values: a hand-worked derivative", () => {
  // loss = sum((x * w + b)^2) with x=3, w=2, b=1  →  7^2 = 49;  dloss/dw = 2*7*3 = 42, dloss/db = 14
  const x = Tensor.scalar(3);
  const w = Tensor.scalar(2);
  const b = Tensor.scalar(1);
  const loss = x.mul(w).add(b).pow(2).sum();
  loss.backward();
  assert.equal(loss.item(), 49);
  assert.equal(w.grad[0], 42);
  assert.equal(b.grad[0], 14);
  assert.equal(x.grad[0], 28);
});

test("a tensor used more than once collects gradient from every use", () => {
  const x = Tensor.scalar(3);
  const y = x.mul(x).add(x); // x^2 + x  →  derivative 2x + 1 = 7
  y.backward();
  assert.equal(x.grad[0], 7);
});

check("add", (a, b) => a.add(b).pow(2).sum(), [rand(3, 4, 1), rand(3, 4, 2)]);
check("add with a row broadcast", (a, b) => a.add(b).pow(2).sum(), [rand(3, 4, 3), rand(1, 4, 4)]);
check("sub", (a, b) => a.sub(b).pow(2).sum(), [rand(2, 3, 5), rand(2, 3, 6)]);
check("mul", (a, b) => a.mul(b).sum(), [rand(3, 4, 7), rand(3, 4, 8)]);
check("mul with a row broadcast", (a, b) => a.mul(b).pow(2).sum(), [rand(3, 4, 9), rand(1, 4, 10)]);
check("mul by itself", (a) => a.mul(a).mul(a).sum(), [rand(2, 2, 11)]);
check("matmul", (a, b) => a.matmul(b).pow(2).sum(), [rand(3, 4, 12), rand(4, 2, 13)]);
check("tanh", (a) => a.tanh().sum(), [rand(3, 3, 14)]);
check("sigmoid", (a) => a.sigmoid().sum(), [rand(3, 3, 15)]);
check("exp", (a) => a.exp().sum(), [rand(2, 3, 16)]);
check("log", (a) => a.pow(2).add(1).log().sum(), [rand(2, 3, 17)]);
check("pow", (a) => a.pow(3).sum(), [rand(2, 3, 18)]);
check("mean", (a) => a.pow(2).mean(), [rand(4, 3, 19)]);
check("mse", (a, b) => a.mse(b), [rand(4, 3, 20), rand(4, 3, 21)]);
check("relu", (a) => a.relu().pow(2).sum(), [rand(4, 4, 22)]); // random values sit away from the kink at 0
check("cross-entropy", (a) => a.crossEntropy([0, 2, 1, 1, 0]), [rand(5, 3, 23)]);
check(
  "a whole two-layer network",
  (x, w1, b1, w2, b2) => x.matmul(w1).add(b1).tanh().matmul(w2).add(b2).crossEntropy([0, 1, 2, 1, 0, 2]),
  [rand(6, 2, 24), rand(2, 5, 25), rand(1, 5, 26), rand(5, 3, 27), rand(1, 3, 28)],
);

check("transpose", (a, b) => a.transpose().mul(b).sum(), [rand(3, 4, 40), rand(4, 3, 41)]);
check("gather, with a repeated row", (a, b) => a.gather([2, 0, 2, 1]).mul(b).sum(), [rand(3, 4, 42), rand(4, 4, 43)]);
check("softmax", (a, b) => a.softmax().mul(b).sum(), [rand(3, 5, 44), rand(3, 5, 45)]);
check("causal softmax", (a, b) => a.softmax({ causal: true }).mul(b).sum(), [rand(5, 5, 46), rand(5, 5, 47)]);
check("layer normalisation", (a, b) => a.layerNorm().mul(b).sum(), [rand(3, 6, 48), rand(3, 6, 49)]);

test("values: transpose, gather, softmax and layer normalisation", () => {
  const a = Tensor.from([[1, 2, 3], [4, 5, 6]]);
  assert.deepEqual(a.transpose().toArray(), [[1, 4], [2, 5], [3, 6]]);
  assert.deepEqual(a.gather([1, 1, 0]).toArray(), [[4, 5, 6], [4, 5, 6], [1, 2, 3]]);
  assert.throws(() => a.gather([2]), /index 2 is not a row from 0 to 1/);

  const p = Tensor.from([[0, 0, 0], [1, 2, 3]]).softmax().toArray();
  assert.ok(p[0].every((v) => Math.abs(v - 1 / 3) < 1e-12));
  assert.ok(Math.abs(p[1][0] + p[1][1] + p[1][2] - 1) < 1e-12);
  assert.ok(p[1][2] > p[1][1] && p[1][1] > p[1][0]);

  const masked = Tensor.from([[5, 9, 9], [1, 1, 9], [0, 0, 0]]).softmax({ causal: true }).toArray();
  assert.deepEqual(masked[0], [1, 0, 0], "the first position can only see itself");
  assert.deepEqual(masked[1], [0.5, 0.5, 0]);
  assert.throws(() => a.softmax({ causal: true }), /square/);

  const n = Tensor.from([[2, 4, 6, 8], [-5, -5, 5, 5]]).layerNorm(0).toArray();
  for (const row of n) {
    assert.ok(Math.abs(row.reduce((s, v) => s + v, 0)) < 1e-12, "mean 0");
    assert.ok(Math.abs(row.reduce((s, v) => s + v * v, 0) / 4 - 1) < 1e-12, "variance 1");
  }
});

const image = { channels: 2, height: 5, width: 4 };
check("convolution", (x, f, b, m) => x.conv2d(f, b, { ...image, size: 3 }).mul(m).sum(), [rand(2, 40, 50), rand(3, 18, 51), rand(1, 3, 52), rand(2, 3 * 3 * 2, 53)]);
check("convolution with padding", (x, f, b, m) => x.conv2d(f, b, { ...image, size: 3, padding: 1 }).mul(m).sum(), [rand(2, 40, 54), rand(3, 18, 55), rand(1, 3, 56), rand(2, 3 * 5 * 4, 57)]);
check("max pooling", (x, m) => x.maxPool2d({ channels: 2, height: 4, width: 6 }).mul(m).sum(), [rand(2, 48, 58), rand(2, 12, 59)]);
check(
  "a whole convolutional network",
  (x, f1, b1, f2, b2, w, b) =>
    x.conv2d(f1, b1, { channels: 1, height: 8, width: 8, size: 3 }).tanh().maxPool2d({ channels: 2, height: 6, width: 6 })
      .conv2d(f2, b2, { channels: 2, height: 3, width: 3, size: 2 }).tanh().matmul(w).add(b).crossEntropy([0, 2, 1]),
  [rand(3, 64, 60), rand(2, 9, 61), rand(1, 2, 62), rand(3, 8, 63), rand(1, 3, 64), rand(12, 3, 65), rand(1, 3, 66)],
);

test("values: convolution and pooling by hand", () => {
  // A 3x3 image and a 2x2 filter that adds the top-left and bottom-right of each window.
  const x = Tensor.from([[1, 2, 3, 4, 5, 6, 7, 8, 9]]);
  const filter = Tensor.from([[1, 0, 0, 1]]);
  const shape = { channels: 1, height: 3, width: 3, size: 2 };
  assert.deepEqual(x.conv2d(filter, Tensor.from([[10]]), shape).toArray(), [[1 + 5 + 10, 2 + 6 + 10, 4 + 8 + 10, 5 + 9 + 10]]);
  // With padding 1 the output is 4x4 and its corners see only one real pixel.
  const padded = x.conv2d(filter, Tensor.from([[0]]), { ...shape, padding: 1 }).toArray()[0];
  assert.equal(padded.length, 16);
  assert.equal(padded[0], 1, "top-left window: only its bottom-right touches the image");
  assert.equal(padded[15], 9, "bottom-right window: only its top-left touches the image");

  const pooled = Tensor.from([[1, 2, 5, 6, 3, 4, 7, 8, -1, -2, 0, 9, -3, -4, 1, 2]]).maxPool2d({ channels: 1, height: 4, width: 4 });
  assert.deepEqual(pooled.toArray(), [[4, 8, -1, 9]]);

  assert.throws(() => x.conv2d(filter, Tensor.from([[0]]), { channels: 1, height: 2, width: 2, size: 2 }), /are not 1x2x2 images/);
  assert.throws(() => x.conv2d(Tensor.from([[1, 2, 3]]), Tensor.from([[0]]), shape), /filters of 3 values/);
  assert.throws(() => x.conv2d(filter, Tensor.from([[0, 0]]), shape), /bias must be 1x1/);
  assert.throws(() => x.maxPool2d({ channels: 1, height: 3, width: 3 }), /does not divide/);
});

test("the gradient checker catches a wrong derivative", () => {
  // The value says 1.01 * sum(x^2), but the recorded derivative is still that of sum(x^2): 1% off.
  const broken = (a) => {
    const out = a.pow(2).sum();
    out.data[0] *= 1.01;
    return out;
  };
  assert.ok(gradcheck(broken, [rand(2, 2, 30)]).maxError > 1e-3);
});

test("softmax and cross-entropy stay finite on extreme scores", () => {
  const probs = softmaxRows(Float64Array.from([1000, 0, -1000, 5, 5, 5]), 2, 3);
  assert.deepEqual(Array.from(probs.subarray(0, 3)), [1, 0, 0]);
  for (const p of probs.subarray(3)) assert.ok(Math.abs(p - 1 / 3) < 1e-12);
  const scores = Tensor.from([[1000, -1000], [-1000, 1000]]);
  const wrong = scores.crossEntropy([1, 0]);
  assert.ok(Number.isFinite(wrong.item()) && wrong.item() > 100);
  wrong.backward();
  assert.ok(scores.grad.every(Number.isFinite));
  assert.equal(Tensor.from([[-800, 800]]).sigmoid().toArray()[0][0], 0);
  assert.ok(Math.abs(Tensor.from([[2, 2, 2, 2]]).crossEntropy([3]).item() - Math.log(4)) < 1e-12, "a uniform guess over 4 classes costs ln 4");
});

test("a very deep calculation does not overflow the stack", () => {
  let x = Tensor.scalar(1);
  const start = x;
  for (let i = 0; i < 50_000; i++) x = x.add(1);
  x.backward();
  assert.equal(x.item(), 50_001);
  assert.equal(start.grad[0], 1);
});

test("mistakes are reported clearly", () => {
  const a = new Tensor(2, 3);
  assert.throws(() => a.matmul(new Tensor(2, 3)), /matmul: 2x3 times 2x3 does not fit/);
  assert.throws(() => a.add(new Tensor(3, 2)), /add: shapes 2x3 and 3x2 do not line up/);
  assert.throws(() => a.backward(), /1x1/);
  assert.throws(() => a.item(), /1x1/);
  assert.throws(() => a.crossEntropy([0]), /2 rows but 1 labels/);
  assert.throws(() => a.crossEntropy([0, 3]), /label 3 is not a column from 0 to 2/);
  assert.throws(() => new Tensor(2, 2, [1, 2, 3]), /Expected 4 values/);
  assert.throws(() => new Tensor(0, 2), /Bad shape/);
  assert.throws(() => Tensor.from([[1, 2], [3]]), /same length/);
});
