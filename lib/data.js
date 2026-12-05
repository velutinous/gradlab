/** Small 2D datasets for classification, and a seeded random number generator so results repeat exactly. */
import { Tensor } from "./tensor.js";

/** mulberry32: a tiny, fast generator. The same seed always gives the same sequence. */
export function seeded(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const gauss = (random) => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const pack = (points) => ({ x: Tensor.from(points.map((p) => [p[0], p[1]])), labels: points.map((p) => p[2]), classes: Math.max(...points.map((p) => p[2])) + 1 });

export const DATASETS = {
  /** Interleaved spiral arms, one per class. The classic problem a straight line cannot solve. */
  spirals(n = 300, { classes = 3, noise = 0.15, random = Math.random } = {}) {
    const per = Math.floor(n / classes);
    const points = [];
    for (let c = 0; c < classes; c++) {
      for (let i = 0; i < per; i++) {
        const radius = i / per;
        const angle = (c * 2 * Math.PI) / classes + radius * 4 + gauss(random) * noise;
        points.push([radius * Math.sin(angle), radius * Math.cos(angle), c]);
      }
    }
    return pack(points);
  },
  /** A disc inside a ring. */
  circles(n = 300, { noise = 0.08, random = Math.random } = {}) {
    const points = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2;
      const radius = (c ? 0.85 : 0.3) + gauss(random) * noise;
      const angle = random() * 2 * Math.PI;
      points.push([radius * Math.cos(angle), radius * Math.sin(angle), c]);
    }
    return pack(points);
  },
  /** Two interlocking crescents. */
  moons(n = 300, { noise = 0.08, random = Math.random } = {}) {
    const points = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2;
      const angle = random() * Math.PI;
      const px = c ? 0.5 - Math.cos(angle) * 0.6 - 0.2 : Math.cos(angle) * 0.6 - 0.3;
      const py = c ? 0.25 - Math.sin(angle) * 0.6 : Math.sin(angle) * 0.6 - 0.25;
      points.push([px + gauss(random) * noise, py + gauss(random) * noise, c]);
    }
    return pack(points);
  },
  /** Opposite corners share a class: exclusive-or. */
  xor(n = 300, { noise = 0.12, random = Math.random } = {}) {
    const points = [];
    for (let i = 0; i < n; i++) {
      const sx = i % 2 ? 1 : -1;
      const sy = i % 4 < 2 ? 1 : -1;
      points.push([sx * 0.5 + gauss(random) * noise, sy * 0.5 + gauss(random) * noise, sx * sy > 0 ? 0 : 1]);
    }
    return pack(points);
  },
};
