#!/usr/bin/env node
// Train the handwritten digit reader on MNIST and save it.
//   node scripts/train-digits.js [folder with the four MNIST .gz files] [epochs]
// The files are downloaded into that folder if they are missing. Everything is seeded.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { Tensor, MLP, Adam, seeded, parseIdx, shiftImage, SIZE } from "../lib/index.js";

const [folder = "data/mnist", epochsArg = "6"] = process.argv.slice(2);
const epochs = Number(epochsArg);
const SOURCE = "https://raw.githubusercontent.com/fgnt/mnist/master/";
const FILES = { trainImages: "train-images-idx3-ubyte.gz", trainLabels: "train-labels-idx1-ubyte.gz", testImages: "t10k-images-idx3-ubyte.gz", testLabels: "t10k-labels-idx1-ubyte.gz" };

mkdirSync(folder, { recursive: true });
const load = async (name) => {
  const path = join(folder, name);
  if (!existsSync(path)) {
    console.log(`Downloading ${name}`);
    const response = await fetch(SOURCE + name);
    if (!response.ok) throw new Error(`Could not download ${name}: ${response.status}`);
    writeFileSync(path, Buffer.from(await response.arrayBuffer()));
  }
  return parseIdx(gunzipSync(readFileSync(path)));
};
const train = { images: await load(FILES.trainImages), labels: await load(FILES.trainLabels) };
const test = { images: await load(FILES.testImages), labels: await load(FILES.testLabels) };
const PIXELS = SIZE * SIZE;
console.log(`${train.labels.dims[0].toLocaleString()} training digits, ${test.labels.dims[0].toLocaleString()} test digits.`);

const random = seeded(1);
const model = new MLP([PIXELS, 128, 64, 10], { activation: "relu", random });
const optimizer = new Adam(model.parameters(), { lr: 0.001 });
const BATCH = 64;
const count = train.labels.dims[0];
const steps = Math.floor(count / BATCH) * epochs;
console.log(`Model: ${model.parameterCount().toLocaleString()} parameters. ${epochs} passes over the data, ${steps.toLocaleString()} steps.`);

/** Accuracy on the test set, plus a table of what was mistaken for what. */
function evaluate() {
  const n = test.labels.dims[0];
  const confusion = Array.from({ length: 10 }, () => new Array(10).fill(0));
  let correct = 0;
  for (let start = 0; start < n; start += 500) {
    const size = Math.min(500, n - start);
    const x = new Tensor(size, PIXELS, Float64Array.from(test.images.data.subarray(start * PIXELS, (start + size) * PIXELS), (v) => v / 255));
    model.predict(x).forEach((guess, i) => {
      const truth = test.labels.data[start + i];
      confusion[truth][guess]++;
      if (guess === truth) correct++;
    });
  }
  return { accuracy: correct / n, confusion };
}

const order = Array.from({ length: count }, (_, i) => i);
const started = Date.now();
const log = [];
let step = 0;
const scratch = new Float64Array(PIXELS);
for (let epoch = 1; epoch <= epochs; epoch++) {
  for (let i = count - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } // shuffle
  let running = 0;
  for (let b = 0; b + BATCH <= count; b += BATCH) {
    step++;
    optimizer.lr = 0.001 * (0.1 + 0.9 * (1 - step / steps)); // ease off towards the end
    const x = new Tensor(BATCH, PIXELS);
    const labels = new Array(BATCH);
    for (let k = 0; k < BATCH; k++) {
      const index = order[b + k];
      for (let p = 0; p < PIXELS; p++) scratch[p] = train.images.data[index * PIXELS + p] / 255;
      // Nudge each digit up to 2 pixels in a random direction, so the model does not depend on exact position.
      shiftImage(scratch, Math.floor(random() * 5) - 2, Math.floor(random() * 5) - 2, x.data, k * PIXELS);
      labels[k] = train.labels.data[index];
    }
    optimizer.zeroGrad();
    const loss = model.forward(x).crossEntropy(labels);
    loss.backward();
    optimizer.step();
    running += loss.item();
  }
  const { accuracy } = evaluate();
  const entry = { epoch, loss: +(running / Math.floor(count / BATCH)).toFixed(4), accuracy: +accuracy.toFixed(4) };
  log.push(entry);
  console.log(`pass ${epoch}  loss ${entry.loss}  test accuracy ${(accuracy * 100).toFixed(2)}%  ${Math.round((Date.now() - started) / 1000)}s`);
}

const { accuracy, confusion } = evaluate();
mkdirSync("models", { recursive: true });
writeFileSync("models/digits.json", JSON.stringify({ accuracy: +accuracy.toFixed(4), testDigits: test.labels.dims[0], log, confusion, ...model.toJSON() }));
console.log(`Saved models/digits.json: ${(accuracy * 100).toFixed(2)}% on ${test.labels.dims[0].toLocaleString()} digits it never trained on.`);

// A fixed sample of test digits, small enough to keep in the repository, so the test suite can re-measure accuracy.
const SAMPLE = 500;
const sample = new Uint8Array(SAMPLE * (PIXELS + 1));
for (let i = 0; i < SAMPLE; i++) {
  const index = i * 20; // every 20th test digit
  sample[i * (PIXELS + 1)] = test.labels.data[index];
  sample.set(test.images.data.subarray(index * PIXELS, (index + 1) * PIXELS), i * (PIXELS + 1) + 1);
}
writeFileSync("data/digits-sample.bin", sample);
console.log(`Saved data/digits-sample.bin: ${SAMPLE} test digits.`);
