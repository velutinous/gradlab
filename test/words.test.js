import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { tokenizeWords, buildVocab, trainWordVectors, WordVectors, flatten2D, seeded } from "../lib/index.js";

test("words are lower-cased and keep inner apostrophes", () => {
  assert.deepEqual(tokenizeWords("Thou know'st 'tis ROMEO's -- 42 times!"), ["thou", "know'st", "tis", "romeo's", "times"]);
  assert.deepEqual(tokenizeWords(""), []);
});

test("the vocabulary keeps repeated words, most frequent first, in a fixed order", () => {
  const { vocab, counts } = buildVocab(["b", "a", "b", "c", "a", "b", "d"], 2);
  assert.deepEqual(vocab, ["b", "a"]);
  assert.deepEqual(counts, [3, 2]);
  assert.deepEqual(buildVocab(["y", "x", "y", "x"], 2).vocab, ["x", "y"], "ties are broken alphabetically");
});

test("words that keep the same company end up close together", () => {
  // Two separate little worlds. Nothing links a sea word to a kitchen word.
  const random = seeded(4);
  const worlds = [["ship", "sail", "wave", "harbour", "anchor", "tide"], ["bread", "oven", "flour", "butter", "knife", "plate"]];
  const text = [];
  for (let chapter = 0; chapter < 40; chapter++) {
    const world = worlds[chapter % 2]; // long chapters, so words from different worlds are almost never neighbours
    for (let i = 0; i < 400; i++) text.push(world[Math.floor(random() * world.length)]);
  }
  const vectors = trainWordVectors(text, { dim: 8, steps: 800, batch: 64, random: seeded(1) });
  assert.equal(vectors.vocab.length, 12);
  for (const world of worlds) {
    const other = worlds.find((w) => w !== world);
    for (const word of world) {
      const nearest = vectors.nearest(word, 5).map((n) => n.word);
      assert.ok(nearest.every((n) => world.includes(n)), `${word}: ${nearest}`);
      assert.ok(vectors.similarity(word, world[0]) > vectors.similarity(word, other[0]), word);
    }
  }
});

test("training is repeatable with the same seed", () => {
  const text = tokenizeWords("the cat sat on the mat and the dog sat on the log ".repeat(40));
  const run = () => trainWordVectors(text, { dim: 4, steps: 30, batch: 16, minCount: 2, random: seeded(3) }).toJSON().vectors;
  assert.equal(run(), run());
});

test("text with nothing repeated is refused with a clear message", () => {
  assert.throws(() => trainWordVectors(["one", "two", "three"], { steps: 1 }), /too few repeated words/);
});

test("vectors are scaled to length 1, and lookups ignore case", () => {
  const v = new WordVectors(["up", "right", "down"], 2, [0, 5, 3, 0, 0, -2]);
  assert.deepEqual([...v.vector("UP")], [0, 1]);
  assert.equal(v.similarity("up", "down"), -1);
  assert.equal(v.similarity("up", "right"), 0);
  assert.deepEqual(v.nearest("up", 5).map((n) => n.word), ["right", "down"], "a word is never its own neighbour");
  assert.equal(v.nearest("sideways"), null);
  assert.equal(v.similarity("up", "sideways"), null);
  assert.equal(v.has("Right"), true);
  assert.throws(() => new WordVectors(["a"], 2, [1]), /does not match/);
});

test("saving as one byte per number keeps the neighbours", () => {
  const random = seeded(8);
  const vocab = Array.from({ length: 40 }, (_, i) => `w${i}`);
  const original = new WordVectors(vocab, 16, Float64Array.from({ length: 40 * 16 }, () => random() - 0.5));
  const loaded = WordVectors.fromJSON(JSON.parse(JSON.stringify(original)));
  assert.equal(loaded.dim, 16);
  assert.equal(loaded.nearest("w0", 1)[0].word, original.nearest("w0", 1)[0].word, "a clear nearest neighbour survives");
  for (const word of ["w0", "w17", "w39"]) {
    for (const other of vocab) assert.ok(Math.abs(loaded.similarity(word, other) - original.similarity(word, other)) < 0.03, `${word} and ${other}`);
  }
});

test("the 2D map keeps far things far and near things near", () => {
  const points = [[10, 0, 0.1], [10.2, 0.1, 0], [-10, 0, 0.1], [-10.1, 0.2, 0], [0, 5, 0], [0, -5, 0.1]];
  const flat = flatten2D(points, 3);
  const gap = (a, b) => Math.hypot(flat[a][0] - flat[b][0], flat[a][1] - flat[b][1]);
  assert.ok(gap(0, 1) < 1 && gap(2, 3) < 1);
  assert.ok(gap(0, 2) > 15);
  assert.ok(Math.abs(gap(4, 5) - 10) < 0.5, "the second axis is found too");
  assert.deepEqual(flatten2D(points, 3), flat, "the same input always gives the same map");
});

test("the saved Shakespeare vectors learned who belongs with whom", () => {
  const vectors = WordVectors.fromJSON(JSON.parse(readFileSync(new URL("../models/words.json", import.meta.url), "utf8")));
  assert.ok(vectors.vocab.length > 3000);
  const near = (word) => vectors.nearest(word, 8).map((n) => n.word);
  assert.ok(near("romeo").includes("juliet"), near("romeo").join(", "));
  assert.ok(near("juliet").includes("romeo"));
  assert.ok(near("king").some((w) => ["richard", "edward", "henry"].includes(w)));
  assert.ok(near("thou").some((w) => ["art", "hast", "dost"].includes(w)));
  assert.ok(near("night").includes("day"));
  assert.ok(vectors.similarity("romeo", "juliet") > vectors.similarity("romeo", "bread"));
});
