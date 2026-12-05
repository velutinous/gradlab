/**
 * Gradient checking: the test that proves backward() is right.
 * Nudge each input a tiny amount, see how much the loss really changes, and
 * compare that with what automatic differentiation says it should be.
 */

/**
 * @param {(...inputs: import("./tensor.js").Tensor[]) => import("./tensor.js").Tensor} lossFn builds a 1x1 loss from the inputs
 * @param {import("./tensor.js").Tensor[]} inputs
 * @returns {{maxError: number, worst: {input: number, index: number, analytic: number, numeric: number} | null}}
 */
export function gradcheck(lossFn, inputs, { step = 1e-6 } = {}) {
  for (const t of inputs) t.zeroGrad();
  lossFn(...inputs).backward();
  const analytic = inputs.map((t) => Float64Array.from(t.grad));

  let maxError = 0;
  let worst = null;
  inputs.forEach((t, k) => {
    for (let i = 0; i < t.data.length; i++) {
      const original = t.data[i];
      t.data[i] = original + step;
      const up = lossFn(...inputs).item();
      t.data[i] = original - step;
      const down = lossFn(...inputs).item();
      t.data[i] = original;
      const numeric = (up - down) / (2 * step); // central difference: error shrinks with step squared
      const a = analytic[k][i];
      const error = Math.abs(a - numeric) / Math.max(1, Math.abs(a), Math.abs(numeric));
      if (error > maxError) {
        maxError = error;
        worst = { input: k, index: i, analytic: a, numeric };
      }
    }
  });
  return { maxError, worst };
}
