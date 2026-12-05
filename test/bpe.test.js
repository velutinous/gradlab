import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { BPETokenizer } from "../lib/index.js";

test("learns the most common pairs first", () => {
  const { tokenizer, tokens } = BPETokenizer.train("aaabdaaabac", 3);
  // The textbook example: "aa" is most common, then "aaa"+... depending on ties; check the outcome, not the route.
  assert.equal(tokenizer.decode(tokens), "aaabdaaabac");
  assert.equal(tokenizer.size, 4 + 3);
  assert.equal(tokenizer.pieces[4], "aa", "the first merge is the most frequent pair");
  assert.ok(tokens.length <= 5, `11 characters shrink to ${tokens.length} tokens`);
  assert.ok(tokenizer.pieces.includes("aaab"));
});

test("round-trips any text made of known characters", () => {
  const text = readFileSync(new URL("../data/shakespeare.txt", import.meta.url), "utf8").slice(0, 30000);
  const { tokenizer, tokens } = BPETokenizer.train(text, 120);
  assert.equal(tokenizer.decode(tokens), text);
  assert.deepEqual(tokenizer.encode(text.slice(0, 3000)), tokens.slice(0, tokenizer.encode(text.slice(0, 3000)).length), "encoding afresh matches what training produced");
  const fresh = "To be, or not to be: that is the question.";
  assert.equal(tokenizer.decode(tokenizer.encode(fresh)), fresh);
  assert.ok(tokenizer.encode(fresh).length < fresh.length * 0.75, "common text takes far fewer tokens than characters");
  assert.ok(tokens.length < text.length * 0.6);
  assert.ok(tokenizer.pieces.some((p) => p.trim() === "the"), "it discovers common words by itself");
});

test("training is deterministic and survives saving", () => {
  const text = "the cat and the hat and the bat sat on the mat. ".repeat(20);
  const a = BPETokenizer.train(text, 30);
  const b = BPETokenizer.train(text, 30);
  assert.deepEqual(a.tokenizer.merges, b.tokenizer.merges);
  const copy = BPETokenizer.fromJSON(JSON.parse(JSON.stringify(a.tokenizer)));
  assert.deepEqual(copy.encode("the bat and the cat"), a.tokenizer.encode("the bat and the cat"));
  assert.deepEqual(copy.pieces, a.tokenizer.pieces);
});

test("edge cases", () => {
  const { tokenizer } = BPETokenizer.train("abcabc", 10);
  assert.deepEqual(tokenizer.encode(""), []);
  assert.equal(tokenizer.decode(tokenizer.encode("a")), "a");
  assert.equal(tokenizer.decode(tokenizer.encode("abc xyz cab")), "abccab", "unknown characters are dropped");
  assert.ok(tokenizer.merges.length < 10, "it stops when no pair repeats");
  assert.equal(BPETokenizer.train("abcd", 5).tokenizer.merges.length, 0);
  assert.throws(() => new BPETokenizer(["a", "b"], [[0, 9]]), /does not exist yet/);
});
