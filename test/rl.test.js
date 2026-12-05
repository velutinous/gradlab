import test from "node:test";
import assert from "node:assert/strict";
import { CARTPOLE, start, physics, failed, step, observe, PolicyAgent, playCartpole, seeded } from "../lib/index.js";

const upright = { x: 0, v: 0, angle: 0, spin: 0 };
const mirror = ({ x, v, angle, spin }) => ({ x: -x, v: -v, angle: -angle, spin: -spin });
const close = (a, b) => Object.keys(a).every((k) => Math.abs(a[k] - b[k]) < 1e-12);

test("physics: a perfectly balanced pole with no push stays put", () => {
  let state = upright;
  for (let i = 0; i < 100; i++) state = physics(state, 0);
  assert.deepEqual(state, upright);
});

test("physics: the world is left-right symmetric", () => {
  let a = { x: 0.3, v: -0.2, angle: 0.05, spin: 0.4 };
  let b = mirror(a);
  for (let i = 0; i < 50; i++) {
    a = physics(a, 10);
    b = physics(b, -10);
    assert.ok(close(a, mirror(b)), `step ${i}`);
  }
});

test("physics: a leaning pole falls the way it leans, and faster as it goes", () => {
  let state = { ...upright, angle: 0.01 };
  let previous = 0;
  for (let i = 0; i < 40; i++) {
    state = physics(state, 0);
    assert.ok(state.spin > previous, "it keeps speeding up");
    previous = state.spin;
  }
  assert.ok(state.angle > 0.01);
});

test("physics: pushing the cart right moves it right and tips the pole left", () => {
  const next = physics(upright, CARTPOLE.push);
  assert.ok(next.v > 0 && next.x > 0);
  assert.ok(next.spin < 0 && next.angle < 0);
});

test("physics: with nothing pushing and no friction, the cart and pole together keep their sideways momentum", () => {
  // Horizontal momentum = cart + pole centre. The pole's centre moves at v + halfLength * spin * cos(angle).
  const momentum = (s) => CARTPOLE.cartMass * s.v + CARTPOLE.poleMass * (s.v + CARTPOLE.halfLength * s.spin * Math.cos(s.angle));
  let state = { x: 0, v: 0.5, angle: 0.1, spin: -0.3 };
  const before = momentum(state);
  for (let i = 0; i < 30; i++) state = physics(state, 0);
  assert.ok(Math.abs(momentum(state) - before) < 0.01, `momentum drifted from ${before} to ${momentum(state)}`);
});

test("the game ends when the pole leans too far or the cart leaves the track", () => {
  assert.equal(failed(upright), false);
  assert.equal(failed({ ...upright, angle: 0.22 }), true);
  assert.equal(failed({ ...upright, x: -2.5 }), true);
  assert.equal(step(upright, 1).done, false);
  assert.equal(observe({ x: 2.4, v: 0, angle: CARTPOLE.angleLimit, spin: 0 })[0], 1);
});

test("starts are seeded: the same seed gives the same start", () => {
  assert.deepEqual(start(seeded(5)), start(seeded(5)));
  assert.notDeepEqual(start(seeded(5)), start(seeded(6)));
});

test("always pushing one way fails quickly", () => {
  const stubborn = { act: () => 1 };
  assert.ok(playCartpole(stubborn, { random: seeded(1) }).steps < 30);
});

test("an untrained agent fails quickly; after practice the same agent balances for the full ten seconds", () => {
  const random = seeded(1);
  const agent = new PolicyAgent({ random });
  const trial = (seed) => { const r = seeded(seed); return Array.from({ length: 10 }, () => playCartpole(agent, { random: r }).steps); };
  const before = trial(77);
  assert.ok(Math.max(...before) < 150, `untrained: ${before}`);
  for (let batch = 0; batch < 40; batch++) agent.learn(Array.from({ length: 8 }, () => playCartpole(agent, { random })));
  const r = seeded(78);
  const after = Array.from({ length: 10 }, () => playCartpole(agent, { random: r, greedy: true }).steps);
  assert.ok(after.every((s) => s === CARTPOLE.maxSteps), `after 320 practice attempts: ${after}`);
});

test("learning makes a rewarded action more likely and a punished one less likely", () => {
  const agent = new PolicyAgent({ random: seeded(2) });
  const seen = [0.1, -0.2, 0.3, 0.05];
  const before = agent.probabilities(seen)[1];
  // Two one-step episodes from the same situation: action 1 earned a reward, action 0 did not.
  for (let i = 0; i < 20; i++) agent.learn([{ observations: [seen], actions: [1], rewards: [1] }, { observations: [seen], actions: [0], rewards: [0] }]);
  assert.ok(agent.probabilities(seen)[1] > before + 0.2);
});

test("a saved agent makes the same choices after loading", () => {
  const agent = new PolicyAgent({ random: seeded(3) });
  const copy = PolicyAgent.fromJSON(JSON.parse(JSON.stringify(agent)));
  const seen = [0.2, 0.1, -0.4, 0.3];
  const [a, b] = [agent.probabilities(seen), copy.probabilities(seen)];
  assert.ok(Math.abs(a[0] - b[0]) < 1e-3);
});
