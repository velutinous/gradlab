#!/usr/bin/env node
// Train the language model on a text file and save it.
//   node scripts/train.js [text file] [output json] [steps] [merges]
// With merges > 0 the model reads word pieces (byte-pair encoding) instead of single letters.
// Everything is seeded, so the same command gives the same model.
import { readFileSync, writeFileSync } from "node:fs";
import { TinyGPT, CharTokenizer, BPETokenizer, sampleWindows, Adam, seeded } from "../lib/index.js";

const [textFile = "data/shakespeare.txt", outFile = "models/shakespeare.json", stepsArg = "3000", mergesArg = "0"] = process.argv.slice(2);
const steps = Number(stepsArg);
const merges = Number(mergesArg);
const text = readFileSync(textFile, "utf8");
const cut = Math.floor(text.length * 0.9); // the last tenth is never trained on, by the model or by the tokenizer
let tokenizer, train, held;
if (merges > 0) {
  const learned = BPETokenizer.train(text.slice(0, cut), merges);
  tokenizer = learned.tokenizer;
  if (tokenizer.chars.length !== new Set(text).size) throw new Error("the held-out text uses characters the training text does not");
  train = tokenizer.encode(text.slice(0, cut));
  held = tokenizer.encode(text.slice(cut));
} else {
  tokenizer = CharTokenizer.fromText(text);
  train = tokenizer.encode(text.slice(0, cut));
  held = tokenizer.encode(text.slice(cut));
}
const tokens = { length: train.length + held.length };
const charsPerToken = (text.length - cut) / held.length; // on the held-out text

const random = seeded(1);
const config = { vocab: tokenizer.size, context: merges > 0 ? 32 : 48, dim: 64, layers: 2, heads: 4 };
const model = new TinyGPT({ ...config, random });
const optimizer = new Adam(model.parameters(), { lr: 0.003 });
const batch = 12;
console.log(`${tokens.length.toLocaleString()} tokens, ${tokenizer.size} distinct, ${charsPerToken.toFixed(2)} characters per token. Model: ${model.parameterCount().toLocaleString()} parameters.`);

const heldLoss = (windows = 40) => model.loss(sampleWindows(held, windows, config.context + 1, seeded(99))).item();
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
// Loss per token is not comparable between tokenizers; loss per character is.
const final = heldLoss(200);
const perChar = final / charsPerToken;
console.log(`held-out: ${final.toFixed(3)} nats per token = ${perChar.toFixed(3)} nats per character`);
const saved = { chars: tokenizer.chars, ...(merges > 0 ? { merges: tokenizer.merges } : {}), log, heldPerChar: +perChar.toFixed(3), ...model.toJSON() };
writeFileSync(outFile, JSON.stringify(saved));
console.log(`Saved ${outFile}`);
