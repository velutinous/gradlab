#!/usr/bin/env node
// Train the language model on a text file and save it.
//   node scripts/train.js [text file] [output json] [steps]
// Everything is seeded, so the same command gives the same model.
import { readFileSync, writeFileSync } from "node:fs";
import { TinyGPT, CharTokenizer, sampleWindows, Adam, seeded } from "../lib/index.js";

const [textFile = "data/shakespeare.txt", outFile = "models/shakespeare.json", stepsArg = "3000"] = process.argv.slice(2);
const steps = Number(stepsArg);
const text = readFileSync(textFile, "utf8");
const tokenizer = CharTokenizer.fromText(text);
const tokens = tokenizer.encode(text);
const split = Math.floor(tokens.length * 0.9);
const train = tokens.slice(0, split);
const held = tokens.slice(split); // the last tenth is never trained on

const random = seeded(1);
const config = { vocab: tokenizer.size, context: 48, dim: 64, layers: 2, heads: 4 };
const model = new TinyGPT({ ...config, random });
const optimizer = new Adam(model.parameters(), { lr: 0.003 });
const batch = 12;
console.log(`${tokens.length.toLocaleString()} characters, ${tokenizer.size} distinct. Model: ${model.parameterCount().toLocaleString()} parameters.`);

const heldLoss = () => model.loss(sampleWindows(held, 40, config.context + 1, seeded(99))).item();
const started = Date.now();
const log = [];
for (let step = 1; step <= steps; step++) {
  optimizer.lr = 0.003 * Math.min(1, step / 100) * (0.1 + 0.9 * (1 - step / steps)); // warm up, then ease off
  optimizer.zeroGrad();
  const loss = model.loss(sampleWindows(train, batch, config.context + 1, random));
  loss.backward();
  optimizer.step();
  if (step % 250 === 0 || step === 1 || step === steps) {
    const entry = { step, train: +loss.item().toFixed(3), held: +heldLoss().toFixed(3) };
    log.push(entry);
    console.log(`step ${String(step).padStart(5)}  loss ${entry.train}  held-out ${entry.held}  ${Math.round((Date.now() - started) / 1000)}s`);
  }
}

const sample = tokenizer.decode([...model.generate(tokenizer.encode("\n"), 300, { temperature: 0.8, random: seeded(7) })]);
console.log(`\n--- sample ---\n${sample}\n`);
writeFileSync(outFile, JSON.stringify({ chars: tokenizer.chars, log, ...model.toJSON() }));
console.log(`Saved ${outFile}`);
