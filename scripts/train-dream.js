#!/usr/bin/env node
// Train a model that learns to draw handwritten digits, and save the half that draws.
//   node scripts/train-dream.js [folder with the MNIST .gz files] [epochs]
// The files are downloaded into that folder if they are missing. Everything is seeded.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { Tensor, VAE, Adam, seeded, parseIdx, SIZE } from "../lib/index.js";

const [folder = "data/mnist", epochsArg = "12"] = process.argv.slice(2);
const epochs = Number(epochsArg);
const SOURCE = "https://raw.githubusercontent.com/fgnt/mnist/master/";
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
const train = await load("train-images-idx3-ubyte.gz");
const test = await load("t10k-images-idx3-ubyte.gz");
const testLabels = await load("t10k-labels-idx1-ubyte.gz");
const PIXELS = SIZE * SIZE;
const pictures = (set, indices) => new Tensor(indices.length, PIXELS, Float64Array.from({ length: indices.length * PIXELS }, (_, k) => set.data[indices[Math.floor(k / PIXELS)] * PIXELS + (k % PIXELS)] / 255));

const random = seeded(1);
const model = new VAE({ random });
const optimizer = new Adam(model.parameters(), { lr: 0.001 });
const BATCH = 100;
const count = train.dims[0];
const stepsTotal = Math.floor(count / BATCH) * epochs;
console.log(`${count.toLocaleString()} digits. Model: ${model.parameterCount().toLocaleString()} parameters. ${epochs} passes, ${stepsTotal.toLocaleString()} steps.`);

const heldOut = () => {
  const r = seeded(99);
  let redraw = 0, tidy = 0;
  for (let start = 0; start < 2000; start += 500) {
    const result = model.loss(pictures(test, Array.from({ length: 500 }, (_, i) => start + i)), r);
    redraw += result.redraw / 4; tidy += result.tidy / 4;
  }
  return { redraw, tidy };
};

const order = Array.from({ length: count }, (_, i) => i);
const started = Date.now();
const log = [];
let step = 0;
for (let epoch = 1; epoch <= epochs; epoch++) {
  for (let i = count - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  for (let b = 0; b + BATCH <= count; b += BATCH) {
    step++;
    optimizer.lr = 0.001 * (1 - 0.8 * (step / stepsTotal));
    optimizer.zeroGrad();
    const { loss } = model.loss(pictures(train, order.slice(b, b + BATCH)), random);
    loss.backward();
    optimizer.step();
  }
  const held = heldOut();
  log.push({ epoch, redraw: +held.redraw.toFixed(1), tidy: +held.tidy.toFixed(2) });
  console.log(`pass ${String(epoch).padStart(2)}  unseen digits: redraw error ${held.redraw.toFixed(1)}, map cost ${held.tidy.toFixed(2)}  ${Math.round((Date.now() - started) / 1000)}s`);
}

// Where 600 unseen digits land on the map, so the page can show which regions hold which digit.
const sample = Array.from({ length: 600 }, (_, i) => i);
const { mean } = model.encode(pictures(test, sample));
const landmarks = sample.map((i, row) => [+mean.data[row * 2].toFixed(2), +mean.data[row * 2 + 1].toFixed(2), testLabels.data[i]]);
writeFileSync("models/dream.json", JSON.stringify({ log, landmarks, ...model.toJSON({ decoderOnly: true }) }));
writeFileSync("/tmp/dream-full.json", JSON.stringify(model.toJSON()));
console.log("Saved models/dream.json");
