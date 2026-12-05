import test from "node:test";
import assert from "node:assert/strict";
import { Tensor, MLP, Linear, SGD, Adam, DATASETS, seeded, accuracy } from "../lib/index.js";

function train(model, optimizer, data, steps) {
  let loss;
  for (let i = 0; i < steps; i++) {
    optimizer.zeroGrad();
    loss = model.forward(data.x).crossEntropy(data.labels);
    loss.backward();
    optimizer.step();
  }
  return loss.item();
}

test("seeded randomness repeats exactly", () => {
  const a = seeded(42);
  const b = seeded(42);
  const first = [a(), a(), a()];
  assert.deepEqual(first, [b(), b(), b()]);
  assert.notDeepEqual(first, [seeded(43)(), 0, 0].slice(0, 3));
  assert.ok(first.every((v) => v >= 0 && v < 1));
  const d1 = DATASETS.spirals(90, { random: seeded(7) });
  const d2 = DATASETS.spirals(90, { random: seeded(7) });
  assert.deepEqual(d1.x.toArray(), d2.x.toArray());
});

test("datasets have the right shape and balanced classes", () => {
  for (const [name, make] of Object.entries(DATASETS)) {
    const d = make(120, { random: seeded(1) });
    assert.equal(d.x.rows, 120, name);
    assert.equal(d.x.cols, 2, name);
    assert.equal(d.labels.length, 120, name);
    const counts = Array.from({ length: d.classes }, (_, c) => d.labels.filter((l) => l === c).length);
    assert.ok(counts.every((n) => n === 120 / d.classes), `${name}: ${counts}`);
    assert.ok(d.x.data.every(Number.isFinite), name);
  }
});

test("starting weights are scaled for the activation", () => {
  const variance = (t) => t.data.reduce((s, v) => s + v * v, 0) / t.data.length;
  const relu = new Linear(200, 200, { activation: "relu", random: seeded(1) });
  const tanh = new Linear(200, 200, { activation: "tanh", random: seeded(1) });
  assert.ok(Math.abs(variance(relu.weights) - 2 / 200) < 0.001);
  assert.ok(Math.abs(variance(tanh.weights) - 1 / 200) < 0.0005);
  assert.ok(relu.bias.data.every((v) => v === 0));
  assert.equal(new MLP([2, 16, 16, 3]).parameterCount(), 2 * 16 + 16 + 16 * 16 + 16 + 16 * 3 + 3);
});

test("an untrained network starts at chance", () => {
  const data = DATASETS.spirals(300, { random: seeded(1) });
  const model = new MLP([2, 16, 3], { random: seeded(2) });
  const loss = model.forward(data.x).crossEntropy(data.labels).item();
  assert.ok(Math.abs(loss - Math.log(3)) < 0.5, `loss ${loss} should be near ln 3`);
});

test("a straight line cannot solve XOR, a hidden layer can", () => {
  const data = DATASETS.xor(200, { random: seeded(3) });
  const line = new MLP([2, 2], { random: seeded(4) });
  train(line, new Adam(line.parameters(), { lr: 0.05 }), data, 300);
  assert.ok(accuracy(line, data.x, data.labels) < 0.8, "no hidden layer: stuck near chance");

  const net = new MLP([2, 8, 2], { activation: "tanh", random: seeded(4) });
  const loss = train(net, new Adam(net.parameters(), { lr: 0.05 }), data, 300);
  assert.ok(loss < 0.1, `loss ${loss}`);
  assert.ok(accuracy(net, data.x, data.labels) > 0.98);
});

test("learns three interleaved spirals", () => {
  const data = DATASETS.spirals(300, { random: seeded(5) });
  const model = new MLP([2, 32, 32, 3], { activation: "tanh", random: seeded(6) });
  const before = accuracy(model, data.x, data.labels);
  train(model, new Adam(model.parameters(), { lr: 0.02 }), data, 600);
  const after = accuracy(model, data.x, data.labels);
  assert.ok(before < 0.6, `starts near chance (${before})`);
  assert.ok(after > 0.95, `ends accurate (${after})`);

  const probs = model.probabilities(Tensor.from([[0, 0], [0.5, 0.5]]));
  assert.equal(probs.length, 6);
  assert.ok(Math.abs(probs[0] + probs[1] + probs[2] - 1) < 1e-12);
});

test("every activation and both optimisers reduce the loss", () => {
  const data = DATASETS.moons(200, { random: seeded(8) });
  for (const activation of ["relu", "tanh", "sigmoid"]) {
    for (const make of [(p) => new SGD(p, { lr: 0.3, momentum: 0.9 }), (p) => new Adam(p, { lr: 0.03 })]) {
      const model = new MLP([2, 16, 2], { activation, random: seeded(9) });
      const start = model.forward(data.x).crossEntropy(data.labels).item();
      const end = train(model, make(model.parameters()), data, 250);
      assert.ok(end < start * 0.7, `${activation}: ${start} → ${end}`); // sigmoid is the slow learner of the three
    }
  }
});

test("optimisers follow their update rules exactly", () => {
  const p = Tensor.scalar(1);
  p.grad[0] = 0.5;
  const sgd = new SGD([p], { lr: 0.1, momentum: 0.9 });
  sgd.step(); // v = 0.5, p = 1 - 0.05
  assert.ok(Math.abs(p.item() - 0.95) < 1e-15);
  sgd.step(); // v = 0.9*0.5 + 0.5 = 0.95, p = 0.95 - 0.095
  assert.ok(Math.abs(p.item() - 0.855) < 1e-15);
  sgd.zeroGrad();
  assert.equal(p.grad[0], 0);

  // Adam's first step moves by almost exactly lr, whatever the gradient's size.
  for (const g of [1e-4, 3, 5000]) {
    const q = Tensor.scalar(2);
    q.grad[0] = g;
    new Adam([q], { lr: 0.01 }).step();
    assert.ok(Math.abs(q.item() - 1.99) < 1e-6, `gradient ${g}`);
  }
  const decayed = Tensor.scalar(10);
  new SGD([decayed], { lr: 0.1, weightDecay: 0.5 }).step(); // no gradient, so only decay acts: 10 - 0.1*5
  assert.equal(decayed.item(), 9.5);
});

test("regression: fits a curve with mean squared error", () => {
  const random = seeded(11);
  const xs = Array.from({ length: 64 }, (_, i) => [i / 32 - 1]);
  const x = Tensor.from(xs);
  const y = Tensor.from(xs.map(([v]) => [Math.sin(3 * v)]));
  const model = new MLP([1, 24, 1], { activation: "tanh", random });
  const optimizer = new Adam(model.parameters(), { lr: 0.02 });
  let loss;
  for (let i = 0; i < 800; i++) {
    optimizer.zeroGrad();
    loss = model.forward(x).mse(y);
    loss.backward();
    optimizer.step();
  }
  assert.ok(loss.item() < 0.005, `mse ${loss.item()}`);
});

test("bad model settings are refused", () => {
  assert.throws(() => new MLP([2]), /at least an input and an output/);
  assert.throws(() => new MLP([2, 2], { activation: "swish" }), /Unknown activation "swish"/);
});
