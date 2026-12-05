/**
 * A variational autoencoder: a model that learns to draw.
 *
 * It has two halves. The encoder squeezes a picture down to a point on a small
 * map (here, just two numbers). The decoder turns any point on the map back into
 * a picture. Trained together, they arrange the map so that similar pictures sit
 * near each other, and every spot in between decodes to something plausible.
 * (Kingma and Welling, 2014.)
 */
import { Tensor } from "./tensor.js";
import { Linear } from "./nn.js";

export class VAE {
  /**
   * @param {{inputs?: number, hidden?: number, latent?: number, random?: () => number}} [options]
   */
  constructor({ inputs = 784, hidden = 160, latent = 2, random = Math.random } = {}) {
    this.config = { inputs, hidden, latent };
    this.encode1 = new Linear(inputs, hidden, { random });
    this.toMean = new Linear(hidden, latent, { random, activation: "tanh" });
    this.toSpread = new Linear(hidden, latent, { random, activation: "tanh" });
    this.decode1 = new Linear(latent, hidden, { random });
    this.decode2 = new Linear(hidden, inputs, { random, activation: "tanh" });
  }

  parameters() {
    return [this.encode1, this.toMean, this.toSpread, this.decode1, this.decode2].flatMap((l) => l.parameters());
  }
  parameterCount() {
    return this.parameters().reduce((n, p) => n + p.data.length, 0);
  }

  /** Where each picture belongs on the map, and how unsure the model is about it (as a log variance). */
  encode(x) {
    const h = this.encode1.forward(x).relu();
    return { mean: this.toMean.forward(h), logVariance: this.toSpread.forward(h) };
  }

  /** Raw scores for each pixel. Pass through a sigmoid to get brightness from 0 to 1. */
  decodeScores(z) {
    return this.decode2.forward(this.decode1.forward(z).relu());
  }

  /** Draw the picture for one point on the map. Plain numbers in, plain numbers out, no gradients kept. */
  draw(point) {
    const scores = this.decodeScores(Tensor.from([Array.from(point)]));
    return Float64Array.from(scores.data, (s) => 1 / (1 + Math.exp(-s)));
  }

  /**
   * The training loss for a batch of pictures (pixel values from 0 to 1).
   * Two parts pull against each other: redraw the picture faithfully, and keep the
   * map tidy (close to a standard bell curve) so that the gaps between pictures mean something.
   * @returns {{loss: Tensor, redraw: number, tidy: number}}
   */
  loss(x, random = Math.random) {
    const rows = x.rows;
    const { mean, logVariance } = this.encode(x);
    // Pick a point near the mean, in a way gradients can flow through: mean + spread x noise.
    const noise = Tensor.randn(rows, this.config.latent, 1, random);
    const z = mean.add(logVariance.mul(0.5).exp().mul(noise));
    const scores = this.decodeScores(z);

    // How surprised the decoder is by each real pixel (cross-entropy), added up per picture.
    const inverse = new Tensor(rows, x.cols, Float64Array.from(x.data, (v) => 1 - v));
    const redraw = x.mul(scores.sigmoid().log()).add(inverse.mul(scores.neg().sigmoid().log())).sum().mul(-1 / rows);
    // How far the map has strayed from a standard bell curve (KL divergence), up to a constant.
    const tidy = mean.pow(2).sum().add(logVariance.exp().sum()).sub(logVariance.sum()).mul(0.5 / rows);
    const constant = 0.5 * this.config.latent;
    return { loss: redraw.add(tidy), redraw: redraw.item(), tidy: tidy.item() - constant };
  }

  /**
   * Save compactly: every weight as a 16-bit number with one scale per layer, packed as base64.
   * @param {{decoderOnly?: boolean}} [options] the decoder is all a page needs in order to draw
   */
  toJSON({ decoderOnly = false } = {}) {
    const layers = decoderOnly ? { decode1: this.decode1, decode2: this.decode2 } : { encode1: this.encode1, toMean: this.toMean, toSpread: this.toSpread, decode1: this.decode1, decode2: this.decode2 };
    const weights = {};
    for (const [name, layer] of Object.entries(layers)) weights[name] = layer.parameters().map(pack);
    return { config: this.config, weights };
  }

  static fromJSON({ config, weights }) {
    const model = new VAE({ ...config, random: () => 0.5 });
    for (const [name, saved] of Object.entries(weights)) {
      if (!(model[name] instanceof Linear)) throw new RangeError(`VAE.fromJSON: unknown layer "${name}"`);
      model[name].parameters().forEach((p, i) => unpack(saved[i], p.data));
    }
    return model;
  }
}

function pack(tensor) {
  let scale = 0;
  for (const v of tensor.data) scale = Math.max(scale, Math.abs(v));
  scale = scale || 1;
  const bytes = new Uint8Array(tensor.data.length * 2);
  tensor.data.forEach((v, i) => {
    const q = Math.round((v / scale) * 32767) & 0xffff;
    bytes[2 * i] = q & 0xff;
    bytes[2 * i + 1] = q >> 8;
  });
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return { scale, data: btoa(binary) };
}

function unpack({ scale, data }, into) {
  const binary = atob(data);
  if (binary.length !== into.length * 2) throw new RangeError("VAE.fromJSON: the saved weights do not match this model shape");
  for (let i = 0; i < into.length; i++) {
    const q = binary.charCodeAt(2 * i) | (binary.charCodeAt(2 * i + 1) << 8);
    into[i] = (((q << 16) >> 16) / 32767) * scale;
  }
}
