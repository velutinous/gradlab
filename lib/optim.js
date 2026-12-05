/** Optimisers: rules for nudging parameters downhill using their gradients. */

class Optimizer {
  constructor(parameters) {
    this.parameters = parameters;
  }
  zeroGrad() {
    for (const p of this.parameters) p.zeroGrad();
  }
}

/** Stochastic gradient descent, with optional momentum and weight decay. */
export class SGD extends Optimizer {
  constructor(parameters, { lr = 0.1, momentum = 0, weightDecay = 0 } = {}) {
    super(parameters);
    Object.assign(this, { lr, momentum, weightDecay });
    this.velocity = parameters.map((p) => new Float64Array(p.data.length));
  }
  step() {
    this.parameters.forEach((p, k) => {
      const v = this.velocity[k];
      for (let i = 0; i < p.data.length; i++) {
        const g = p.grad[i] + this.weightDecay * p.data[i];
        v[i] = this.momentum * v[i] + g;
        p.data[i] -= this.lr * v[i];
      }
    });
  }
}

/**
 * Adam: keeps a running average of each gradient and of its square, so every
 * parameter gets its own step size. (Kingma and Ba, 2015.)
 */
export class Adam extends Optimizer {
  constructor(parameters, { lr = 0.01, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8, weightDecay = 0 } = {}) {
    super(parameters);
    Object.assign(this, { lr, beta1, beta2, epsilon, weightDecay });
    this.m = parameters.map((p) => new Float64Array(p.data.length));
    this.v = parameters.map((p) => new Float64Array(p.data.length));
    this.t = 0;
  }
  step() {
    this.t++;
    // The averages start at zero, which biases them low early on. These factors correct for that.
    const fix1 = 1 - this.beta1 ** this.t;
    const fix2 = 1 - this.beta2 ** this.t;
    this.parameters.forEach((p, k) => {
      const m = this.m[k];
      const v = this.v[k];
      for (let i = 0; i < p.data.length; i++) {
        const g = p.grad[i] + this.weightDecay * p.data[i];
        m[i] = this.beta1 * m[i] + (1 - this.beta1) * g;
        v[i] = this.beta2 * v[i] + (1 - this.beta2) * g * g;
        p.data[i] -= (this.lr * (m[i] / fix1)) / (Math.sqrt(v[i] / fix2) + this.epsilon);
      }
    });
  }
}
