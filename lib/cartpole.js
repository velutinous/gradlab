/**
 * A pole hinged on a cart that slides along a track. Push the cart left or
 * right to keep the pole from falling. The classic control problem
 * (Barto, Sutton and Anderson, 1983), with the physics written out here.
 *
 * Everything is a pure function of the state, so a run can be replayed exactly.
 */
export const CARTPOLE = {
  gravity: 9.8,
  cartMass: 1.0,
  poleMass: 0.1,
  halfLength: 0.5, // metres from the hinge to the pole's centre
  push: 10, // newtons
  dt: 0.02, // seconds per step
  trackLimit: 2.4, // metres either side of centre
  angleLimit: (12 * Math.PI) / 180, // radians from upright
  maxSteps: 500, // ten seconds
};

/** @typedef {{x: number, v: number, angle: number, spin: number}} CartState angle is from upright, positive leaning right */

/** A starting state: everything within a hair of centred and upright. */
export function start(random = Math.random) {
  const small = () => (random() - 0.5) * 0.1;
  return { x: small(), v: small(), angle: small(), spin: small() };
}

/**
 * Advance the physics by one time step under a sideways force on the cart.
 * @param {CartState} state
 * @param {number} force newtons, positive to the right
 * @returns {CartState}
 */
export function physics({ x, v, angle, spin }, force, p = CARTPOLE) {
  const total = p.cartMass + p.poleMass;
  const sin = Math.sin(angle);
  const cos = Math.cos(angle);
  const shove = (force + p.poleMass * p.halfLength * spin * spin * sin) / total;
  const spinRate = (p.gravity * sin - cos * shove) / (p.halfLength * (4 / 3 - (p.poleMass * cos * cos) / total));
  const acceleration = shove - (p.poleMass * p.halfLength * spinRate * cos) / total;
  // Update the speeds first, then move with the new speeds: steadier than the plain Euler method.
  const nextV = v + p.dt * acceleration;
  const nextSpin = spin + p.dt * spinRate;
  return { x: x + p.dt * nextV, v: nextV, angle: angle + p.dt * nextSpin, spin: nextSpin };
}

/** Has the pole fallen too far, or the cart run off the track? */
export function failed(state, p = CARTPOLE) {
  return Math.abs(state.x) > p.trackLimit || Math.abs(state.angle) > p.angleLimit;
}

/**
 * One step of the game. Actions: 0 pushes left, 1 pushes right. There is no "do nothing".
 * @returns {{state: CartState, done: boolean}}
 */
export function step(state, action, p = CARTPOLE) {
  const next = physics(state, action === 1 ? p.push : -p.push, p);
  return { state: next, done: failed(next, p) };
}

/** What the agent sees: the four numbers, scaled to be roughly between -1 and 1. */
export function observe({ x, v, angle, spin }, p = CARTPOLE) {
  return [x / p.trackLimit, v / 2, angle / p.angleLimit, spin / 2];
}
