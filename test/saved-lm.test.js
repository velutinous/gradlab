import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { TinyGPT, BPETokenizer, seeded } from "../lib/index.js";

const saved = JSON.parse(readFileSync(new URL("../models/shakespeare-bpe.json", import.meta.url), "utf8"));
const text = readFileSync(new URL("../data/shakespeare.txt", import.meta.url), "utf8");

test("the saved word-piece model and its tokenizer fit together", () => {
  const tokenizer = BPETokenizer.fromJSON(saved);
  const model = TinyGPT.fromJSON(saved);
  assert.equal(model.config.vocab, tokenizer.size);
  const unseen = text.slice(-2000);
  const tokens = tokenizer.encode(unseen);
  assert.equal(tokenizer.decode(tokens), unseen, "the tokenizer round-trips text it was not trained on");
  assert.ok(tokens.length < unseen.length * 0.6, "unseen text takes far fewer chunks than characters");
});

test("the saved word-piece model predicts unseen text far better than guessing", () => {
  const tokenizer = BPETokenizer.fromJSON(saved);
  const model = TinyGPT.fromJSON(saved);
  const tokens = tokenizer.encode(text.slice(-3000));
  const windows = [];
  for (let i = 0; i + model.config.context + 1 <= tokens.length && windows.length < 20; i += model.config.context) windows.push(tokens.slice(i, i + model.config.context + 1));
  const loss = model.loss(windows).item();
  assert.ok(loss < 4, `loss per chunk ${loss.toFixed(2)} on unseen text; guessing would be ${Math.log(tokenizer.size).toFixed(2)}`);
  const written = tokenizer.decode([...model.generate(tokenizer.encode("ROMEO:"), 30, { random: seeded(3) })]);
  assert.ok(written.length > 30, "it writes text");
});
