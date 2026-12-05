#!/usr/bin/env node
// Learn word vectors from Shakespeare and save them.
//   node scripts/train-words.js [text file] [output json] [steps]
// With no text file, it downloads the full "tiny Shakespeare" collection (1.1 MB, public domain)
// into data/shakespeare-full.txt. The repository itself only carries the first 300,000 characters.
// Seeded, so the same command gives the same vectors.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { tokenizeWords, trainWordVectors, seeded } from "../lib/index.js";

const SOURCE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt";
let [textFile, outFile = "models/words.json", stepsArg = "12000"] = process.argv.slice(2);
if (!textFile) {
  textFile = "data/shakespeare-full.txt";
  if (!existsSync(textFile)) {
    console.log(`Downloading ${SOURCE}`);
    const response = await fetch(SOURCE);
    if (!response.ok) throw new Error(`Download failed: ${response.status}`);
    writeFileSync(textFile, await response.text());
  }
}
const words = tokenizeWords(readFileSync(textFile, "utf8"));
const started = Date.now();
const vectors = trainWordVectors(words, {
  dim: 48,
  steps: Number(stepsArg),
  random: seeded(1),
  onProgress: (step, loss) => step % 2000 === 0 && console.log(`step ${String(step).padStart(6)}  loss ${loss.toFixed(3)}  ${Math.round((Date.now() - started) / 1000)}s`),
});
console.log(`${words.length.toLocaleString()} words read, ${vectors.vocab.length.toLocaleString()} distinct words kept (those used at least 5 times).`);
for (const word of ["romeo", "king", "father", "night", "thou", "death"]) {
  console.log(`${word.padEnd(8)} ${vectors.nearest(word, 6).map((n) => n.word).join(", ")}`);
}
writeFileSync(outFile, JSON.stringify({ source: "tiny Shakespeare, 1.1 MB", words: words.length, ...vectors.toJSON() }));
console.log(`Saved ${outFile}`);
